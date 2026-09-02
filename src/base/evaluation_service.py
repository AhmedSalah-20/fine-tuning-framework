"""
evaluation_service.py - Real model evaluation on test datasets
Calculates Accuracy, Precision, Recall, F1-Score, and detailed metrics
WITH REAL MODEL INFERENCE (limited to 100 samples by default for speed)
"""
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
from datasets import load_from_disk
import torch

# Import inference engines
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.stt_engine import STTEngine
from src.inference.llm_engine import LLMEngine
from src.inference.tts_router import TTSEngineRegistry

# Evaluation metrics calculations
def calculate_accuracy(predictions: List[str], references: List[str]) -> float:
    """Calculate accuracy: % of exact matches"""
    if not predictions or not references:
        return 0.0
    correct = sum(1 for p, r in zip(predictions, references) if p.strip().lower() == r.strip().lower())
    return correct / len(predictions)


def calculate_wer_components(prediction: str, reference: str) -> Dict[str, int]:
    """Calculate WER components: insertions, deletions, substitutions"""
    pred_words = prediction.strip().lower().split()
    ref_words = reference.strip().lower().split()
    
    # Simple Levenshtein distance for words
    d = np.zeros((len(ref_words) + 1, len(pred_words) + 1), dtype=int)
    
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(pred_words) + 1):
        d[0][j] = j
    
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(pred_words) + 1):
            if ref_words[i-1] == pred_words[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                substitution = d[i-1][j-1] + 1
                insertion = d[i][j-1] + 1
                deletion = d[i-1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)
    
    # Backtrack to count operations
    i, j = len(ref_words), len(pred_words)
    insertions = deletions = substitutions = 0
    
    while i > 0 or j > 0:
        if i == 0:
            insertions += j
            break
        elif j == 0:
            deletions += i
            break
        elif ref_words[i-1] == pred_words[j-1]:
            i -= 1
            j -= 1
        else:
            if d[i][j] == d[i-1][j-1] + 1:  # substitution
                substitutions += 1
                i -= 1
                j -= 1
            elif d[i][j] == d[i][j-1] + 1:  # insertion
                insertions += 1
                j -= 1
            else:  # deletion
                deletions += 1
                i -= 1
    
    return {
        'insertions': insertions,
        'deletions': deletions,
        'substitutions': substitutions,
        'total_words': len(ref_words)
    }


def calculate_stt_metrics(predictions: List[str], references: List[str]) -> Dict[str, Any]:
    """Calculate STT-specific metrics: WER, CER, Accuracy with breakdown"""
    if not predictions or not references:
        return {}
    
    # Word-level metrics
    total_insertions = total_deletions = total_substitutions = total_words = 0
    
    for pred, ref in zip(predictions, references):
        components = calculate_wer_components(pred, ref)
        total_insertions += components['insertions']
        total_deletions += components['deletions']
        total_substitutions += components['substitutions']
        total_words += components['total_words']
    
    wer = (total_insertions + total_deletions + total_substitutions) / total_words if total_words > 0 else 0
    accuracy = 1 - wer
    
    # Character-level (CER)
    total_char_errors = 0
    total_chars = 0
    for pred, ref in zip(predictions, references):
        pred_chars = list(pred.strip().lower())
        ref_chars = list(ref.strip().lower())
        
        # Simple character-level Levenshtein
        d = np.zeros((len(ref_chars) + 1, len(pred_chars) + 1), dtype=int)
        for i in range(len(ref_chars) + 1):
            d[i][0] = i
        for j in range(len(pred_chars) + 1):
            d[0][j] = j
        
        for i in range(1, len(ref_chars) + 1):
            for j in range(1, len(pred_chars) + 1):
                if ref_chars[i-1] == pred_chars[j-1]:
                    d[i][j] = d[i-1][j-1]
                else:
                    d[i][j] = min(d[i-1][j-1] + 1, d[i][j-1] + 1, d[i-1][j] + 1)
        
        total_char_errors += d[len(ref_chars)][len(pred_chars)]
        total_chars += len(ref_chars)
    
    cer = total_char_errors / total_chars if total_chars > 0 else 0
    
    return {
        'accuracy': accuracy,
        'wer': wer,
        'cer': cer,
        'insertions': total_insertions,
        'deletions': total_deletions,
        'substitutions': total_substitutions,
        'total_words': total_words,
        'insertion_rate': total_insertions / total_words if total_words > 0 else 0,
        'deletion_rate': total_deletions / total_words if total_words > 0 else 0,
        'substitution_rate': total_substitutions / total_words if total_words > 0 else 0
    }


def calculate_llm_metrics(predictions: List[str], references: List[str]) -> Dict[str, Any]:
    """Calculate LLM-specific metrics"""
    if not predictions or not references:
        return {}
    
    # Exact match accuracy
    exact_matches = sum(1 for p, r in zip(predictions, references) if p.strip() == r.strip())
    exact_match_accuracy = exact_matches / len(predictions)
    
    # Token-level accuracy (simplified)
    total_correct_tokens = 0
    total_tokens = 0
    
    for pred, ref in zip(predictions, references):
        pred_tokens = pred.strip().split()
        ref_tokens = ref.strip().split()
        
        # Count matching tokens at same positions
        for i in range(min(len(pred_tokens), len(ref_tokens))):
            if pred_tokens[i] == ref_tokens[i]:
                total_correct_tokens += 1
        
        total_tokens += len(ref_tokens)
    
    token_accuracy = total_correct_tokens / total_tokens if total_tokens > 0 else 0
    
    # Average response length
    avg_pred_length = np.mean([len(p.split()) for p in predictions])
    avg_ref_length = np.mean([len(r.split()) for r in references])
    
    return {
        'exact_match_accuracy': exact_match_accuracy,
        'token_accuracy': token_accuracy,
        'avg_prediction_length': avg_pred_length,
        'avg_reference_length': avg_ref_length,
        'length_ratio': avg_pred_length / avg_ref_length if avg_ref_length > 0 else 0
    }


def calculate_tts_metrics(predictions: List[Any], references: List[Any]) -> Dict[str, Any]:
    """Calculate TTS-specific metrics (limited without audio analysis)"""
    # For TTS, metrics are mostly perceptual
    # We can return basic stats
    return {
        'total_samples': len(predictions),
        'note': 'TTS evaluation requires perceptual testing (MOS scores). Use Inference Test for qualitative assessment.'
    }


def load_test_dataset(model_type: str, dataset_path: str) -> Optional[Any]:
    """Load test dataset from Gold output"""
    try:
        gold_dir = Path("outputs/gold") / model_type / dataset_path
        
        # Look for test split
        test_path = gold_dir / "test"
        if test_path.exists():
            return load_from_disk(str(test_path))
        
        # Fallback to val split
        val_path = gold_dir / "val"
        if val_path.exists():
            return load_from_disk(str(val_path))
        
        return None
    except Exception as e:
        print(f"Error loading test dataset: {e}")
        return None


def evaluate_model(
    model_type: str,
    trained_model_run_id: str,
    test_dataset_path: str,
    max_samples: Optional[int] = 100  # Default 100 for fast evaluation
) -> Dict[str, Any]:
    """
    Run REAL evaluation on a TRAINED model adapter with actual inference
    
    Args:
        model_type: 'stt', 'llm', or 'tts'
        trained_model_run_id: Training run ID (loads adapter from outputs/training/{model_type}/{run_id}/adapter)
        test_dataset_path: Path to test dataset (from outputs/gold)
        max_samples: Limit number of samples (default 100 for speed)
    
    Returns:
        Dictionary with metrics and sample predictions
    """
    start_time = time.time()
    
    # Find the trained model adapter
    possible_paths = [
        Path("outputs/training") / model_type / trained_model_run_id / "adapter",
        Path("outputs/training") / model_type / trained_model_run_id,
        Path("outputs/adapters") / model_type / trained_model_run_id,
        Path("outputs/adapters") / model_type / trained_model_run_id / "adapter"
    ]
    
    adapter_path = None
    for path in possible_paths:
        if path.exists() and (path / "adapter_config.json").exists():
            adapter_path = path
            break
    
    if not adapter_path:
        return {'error': f'Trained model adapter not found for: {trained_model_run_id}'}
    
    # Load test dataset
    test_dataset = load_test_dataset(model_type, test_dataset_path)
    if test_dataset is None:
        return {'error': 'Could not load test dataset'}
    
    total_samples = len(test_dataset)
    
    # Limit samples (default 100 for reasonable speed)
    if max_samples is None:
        max_samples = 100
    
    if max_samples and max_samples < total_samples:
        num_samples = max_samples
        test_dataset = test_dataset.select(range(max_samples))
    else:
        num_samples = total_samples
    
    print(f"\n{'='*60}")
    print(f"EVALUATION: {model_type.upper()} - {trained_model_run_id}")
    print(f"Adapter: {adapter_path}")
    print(f"Samples: {num_samples}")
    print(f"{'='*60}\n")
    
    predictions = []
    references = []
    samples = []
    inference_times = []
    
    try:
        if model_type == 'stt':
            # Load STT engine with trained adapter
            print(f"Loading STT model with adapter: {adapter_path}")
            
            # Get base model from adapter config
            adapter_config_path = adapter_path / "adapter_config.json"
            with open(adapter_config_path, 'r') as f:
                adapter_config = json.load(f)
            base_model_id = adapter_config.get('base_model_name_or_path', 'openai/whisper-small')
            
            stt_engine = STTEngine(
                model_id=base_model_id,
                adapter_path=str(adapter_path)
            )
            print(f"✓ Loaded STT model: {base_model_id}")
            print(f"✓ With adapter: {trained_model_run_id}\n")
            
            print(f"Running STT inference on {num_samples} samples...")
            print("-" * 60)
            
            # Run inference on each sample
            for i, item in enumerate(test_dataset):
                try:
                    audio_array = item['audio']['array']
                    sampling_rate = item['audio']['sampling_rate']
                    reference = item.get('transcript', '')
                    
                    # Time the inference
                    t0 = time.time()
                    prediction = stt_engine.transcribe_array(audio_array, sampling_rate)
                    inference_time = time.time() - t0
                    inference_times.append(inference_time)
                    
                    predictions.append(prediction)
                    references.append(reference)
                    
                    if i < 10:  # Save first 10 samples
                        samples.append({
                            'index': i,
                            'reference': reference,
                            'prediction': prediction,
                            'correct': prediction.strip().lower() == reference.strip().lower(),
                            'inference_time': inference_time
                        })
                    
                    if (i + 1) % 10 == 0:
                        avg_time = np.mean(inference_times[-10:])
                        print(f"  [{i + 1:3d}/{num_samples}] Avg time: {avg_time:.3f}s")
                        
                except Exception as e:
                    print(f"  [ERROR] Sample {i}: {str(e)[:50]}")
                    predictions.append("")
                    references.append(item.get('transcript', ''))
            
            # Calculate metrics
            print("\nCalculating metrics...")
            metrics = calculate_stt_metrics(predictions, references)
            metrics['accuracy_pct'] = metrics['accuracy'] * 100
            metrics['wer_pct'] = metrics['wer'] * 100
            metrics['cer_pct'] = metrics['cer'] * 100
            metrics['avg_inference_time'] = np.mean(inference_times) if inference_times else 0
            
            # Calculate Precision, Recall, F1
            # For STT: Precision = correct_words / predicted_words, Recall = correct_words / reference_words
            total_pred_words = sum(len(p.split()) for p in predictions)
            total_ref_words = metrics['total_words']
            total_errors = metrics['insertions'] + metrics['deletions'] + metrics['substitutions']
            correct_words = total_ref_words - total_errors
            
            precision = correct_words / total_pred_words if total_pred_words > 0 else 0
            recall = correct_words / total_ref_words if total_ref_words > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics['precision'] = precision * 100
            metrics['recall'] = recall * 100
            metrics['f1_score'] = f1_score * 100
            
            print(f"\n{'='*60}")
            print(f"STT EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"  Accuracy:  {metrics['accuracy_pct']:.2f}%")
            print(f"  Precision: {metrics['precision']:.2f}%")
            print(f"  Recall:    {metrics['recall']:.2f}%")
            print(f"  F1-Score:  {metrics['f1_score']:.2f}%")
            print(f"  WER:       {metrics['wer_pct']:.2f}%")
            print(f"  CER:       {metrics['cer_pct']:.2f}%")
            print(f"  Avg Time:  {metrics['avg_inference_time']:.3f}s")
            print(f"{'='*60}\n")
            
        elif model_type == 'llm':
            # Load LLM engine with trained adapter
            print(f"Loading LLM model with adapter: {adapter_path}")
            
            # Get base model from adapter config
            adapter_config_path = adapter_path / "adapter_config.json"
            with open(adapter_config_path, 'r') as f:
                adapter_config = json.load(f)
            base_model_id = adapter_config.get('base_model_name_or_path', 'Qwen/Qwen2.5-0.5B-Instruct')
            
            llm_engine = LLMEngine(
                model_id=base_model_id,
                adapter_path=str(adapter_path)
            )
            print(f"✓ Loaded LLM model: {base_model_id}")
            print(f"✓ With adapter: {trained_model_run_id}\n")
            
            print(f"Running LLM inference on {num_samples} samples...")
            print("-" * 60)
            
            # Run inference on each sample
            for i, item in enumerate(test_dataset):
                try:
                    # Extract prompt
                    if 'text_formatted' in item:
                        text = item['text_formatted']
                        if '<|im_start|>user' in text:
                            parts = text.split('<|im_start|>user')
                            if len(parts) > 1:
                                prompt = parts[-1].split('<|im_end|>')[0].strip()
                            else:
                                prompt = text
                        else:
                            prompt = text
                    else:
                        prompt = item.get('prompt', item.get('question', ''))
                    
                    reference = item.get('response', item.get('answer', ''))
                    
                    # Time the inference
                    t0 = time.time()
                    prediction = llm_engine.generate(
                        prompt,
                        max_new_tokens=128,
                        temperature=0.7,
                        top_p=0.9
                    )
                    inference_time = time.time() - t0
                    inference_times.append(inference_time)
                    
                    predictions.append(prediction)
                    references.append(reference)
                    
                    if i < 10:
                        samples.append({
                            'index': i,
                            'prompt': prompt[:100] + '...' if len(prompt) > 100 else prompt,
                            'reference': reference[:100] + '...' if len(reference) > 100 else reference,
                            'prediction': prediction[:100] + '...' if len(prediction) > 100 else prediction,
                            'correct': prediction.strip() == reference.strip(),
                            'inference_time': inference_time
                        })
                    
                    if (i + 1) % 10 == 0:
                        avg_time = np.mean(inference_times[-10:])
                        print(f"  [{i + 1:3d}/{num_samples}] Avg time: {avg_time:.3f}s")
                        
                except Exception as e:
                    print(f"  [ERROR] Sample {i}: {str(e)[:50]}")
                    predictions.append("")
                    references.append(reference if 'reference' in locals() else "")
            
            # Calculate metrics
            print("\nCalculating metrics...")
            metrics = calculate_llm_metrics(predictions, references)
            metrics['accuracy_pct'] = metrics['exact_match_accuracy'] * 100
            metrics['token_accuracy_pct'] = metrics['token_accuracy'] * 100
            metrics['avg_inference_time'] = np.mean(inference_times) if inference_times else 0
            
            # For LLM: Use token accuracy as precision/recall proxy
            precision = metrics['token_accuracy']
            recall = metrics['token_accuracy']
            f1_score = metrics['token_accuracy']  # Simplified
            
            metrics['precision'] = precision * 100
            metrics['recall'] = recall * 100
            metrics['f1_score'] = f1_score * 100
            
            print(f"\n{'='*60}")
            print(f"LLM EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"  Exact Match:   {metrics['accuracy_pct']:.2f}%")
            print(f"  Token Accuracy: {metrics['token_accuracy_pct']:.2f}%")
            print(f"  Precision:     {metrics['precision']:.2f}%")
            print(f"  Recall:        {metrics['recall']:.2f}%")
            print(f"  F1-Score:      {metrics['f1_score']:.2f}%")
            print(f"  Avg Time:      {metrics['avg_inference_time']:.3f}s")
            print(f"{'='*60}\n")
            
        elif model_type == 'tts':
            print("TTS evaluation requires perceptual testing (MOS scores).")
            metrics = {
                'total_samples': num_samples,
                'note': 'TTS evaluation requires human listening tests (MOS scores).'
            }
            samples = []
            
        else:
            return {'error': 'Unknown model type'}
    
    except Exception as e:
        import traceback
        print(f"\n[EVALUATION ERROR] {e}")
        traceback.print_exc()
        return {'error': f'Evaluation failed: {str(e)}'}
    
    elapsed = time.time() - start_time
    
    print(f"✓ Evaluation complete in {elapsed:.2f}s\n")
    
    return {
        'model_type': model_type,
        'trained_model_run_id': trained_model_run_id,
        'adapter_path': str(adapter_path),
        'test_dataset': test_dataset_path,
        'num_samples': num_samples,
        'total_dataset_size': total_samples,
        'elapsed_seconds': elapsed,
        'metrics': metrics,
        'samples': samples,
        'timestamp': time.time()
    }
    start_time = time.time()
    
    # Load test dataset
    test_dataset = load_test_dataset(model_type, test_dataset_path)
    if test_dataset is None:
        return {'error': 'Could not load test dataset'}
    
    total_samples = len(test_dataset)
    
    # Limit samples (default 100 for reasonable speed)
    if max_samples is None:
        max_samples = 100
    
    if max_samples and max_samples < total_samples:
        num_samples = max_samples
        test_dataset = test_dataset.select(range(max_samples))
    else:
        num_samples = total_samples
    
    print(f"\n{'='*60}")
    print(f"Starting REAL evaluation: {model_type.upper()} on {num_samples} samples")
    print(f"{'='*60}\n")
    
    predictions = []
    references = []
    samples = []
    inference_times = []
    
    try:
        if model_type == 'stt':
            # Load STT engine
            print("Loading STT model...")
            if model_id == 'deployed' or not model_id:
                # Use deployed model from inference_config.yaml
                stt_engine = STTEngine()
                print("✓ Loaded deployed STT model")
            else:
                # Use specific model
                print(f"Loading STT model: {model_id}")
                stt_engine = STTEngine()  # Will use inference_config.yaml
                print(f"✓ Loaded STT model: {model_id}")
            
            print(f"\nRunning STT inference on {num_samples} samples...")
            print("-" * 60)
            
            # Run inference on each sample
            for i, item in enumerate(test_dataset):
                try:
                    audio_array = item['audio']['array']
                    sampling_rate = item['audio']['sampling_rate']
                    reference = item.get('transcript', '')
                    
                    # Time the inference
                    t0 = time.time()
                    prediction = stt_engine.transcribe_array(audio_array, sampling_rate)
                    inference_time = time.time() - t0
                    inference_times.append(inference_time)
                    
                    predictions.append(prediction)
                    references.append(reference)
                    
                    if i < 10:  # Save first 10 samples
                        samples.append({
                            'index': i,
                            'reference': reference,
                            'prediction': prediction,
                            'correct': prediction.strip().lower() == reference.strip().lower(),
                            'inference_time': inference_time
                        })
                    
                    if (i + 1) % 10 == 0:
                        avg_time = np.mean(inference_times[-10:])
                        print(f"  [{i + 1:3d}/{num_samples}] Avg time: {avg_time:.3f}s")
                        
                except Exception as e:
                    print(f"  [ERROR] Sample {i}: {str(e)[:50]}")
                    # Use empty string on error
                    predictions.append("")
                    references.append(item.get('transcript', ''))
            
            # Calculate metrics
            print("\nCalculating metrics...")
            metrics = calculate_stt_metrics(predictions, references)
            metrics['accuracy_pct'] = metrics['accuracy'] * 100
            metrics['wer_pct'] = metrics['wer'] * 100
            metrics['cer_pct'] = metrics['cer'] * 100
            metrics['avg_inference_time'] = np.mean(inference_times) if inference_times else 0
            
            print(f"\n{'='*60}")
            print(f"STT EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"  Accuracy: {metrics['accuracy_pct']:.2f}%")
            print(f"  WER:      {metrics['wer_pct']:.2f}%")
            print(f"  CER:      {metrics['cer_pct']:.2f}%")
            print(f"  Avg Time: {metrics['avg_inference_time']:.3f}s")
            print(f"{'='*60}\n")
            
        elif model_type == 'llm':
            # Load LLM engine
            print("Loading LLM model...")
            if model_id == 'deployed' or not model_id:
                llm_engine = LLMEngine()
                print("✓ Loaded deployed LLM model")
            else:
                print(f"Loading LLM model: {model_id}")
                llm_engine = LLMEngine()
                print(f"✓ Loaded LLM model: {model_id}")
            
            print(f"\nRunning LLM inference on {num_samples} samples...")
            print("-" * 60)
            
            # Run inference on each sample
            for i, item in enumerate(test_dataset):
                try:
                    # Extract prompt - handle different formats
                    if 'text_formatted' in item:
                        # ChatML format - extract last user message
                        text = item['text_formatted']
                        # Simple extraction of last user turn
                        if '<|im_start|>user' in text:
                            parts = text.split('<|im_start|>user')
                            if len(parts) > 1:
                                prompt = parts[-1].split('<|im_end|>')[0].strip()
                            else:
                                prompt = text
                        else:
                            prompt = text
                    else:
                        prompt = item.get('prompt', item.get('question', ''))
                    
                    reference = item.get('response', item.get('answer', ''))
                    
                    # Time the inference
                    t0 = time.time()
                    prediction = llm_engine.generate(
                        prompt,
                        max_new_tokens=128,
                        temperature=0.7,
                        top_p=0.9
                    )
                    inference_time = time.time() - t0
                    inference_times.append(inference_time)
                    
                    predictions.append(prediction)
                    references.append(reference)
                    
                    if i < 10:
                        samples.append({
                            'index': i,
                            'prompt': prompt[:100] + '...' if len(prompt) > 100 else prompt,
                            'reference': reference[:100] + '...' if len(reference) > 100 else reference,
                            'prediction': prediction[:100] + '...' if len(prediction) > 100 else prediction,
                            'correct': prediction.strip() == reference.strip(),
                            'inference_time': inference_time
                        })
                    
                    if (i + 1) % 10 == 0:
                        avg_time = np.mean(inference_times[-10:])
                        print(f"  [{i + 1:3d}/{num_samples}] Avg time: {avg_time:.3f}s")
                        
                except Exception as e:
                    print(f"  [ERROR] Sample {i}: {str(e)[:50]}")
                    predictions.append("")
                    references.append(reference if 'reference' in locals() else "")
            
            # Calculate metrics
            print("\nCalculating metrics...")
            metrics = calculate_llm_metrics(predictions, references)
            metrics['accuracy_pct'] = metrics['exact_match_accuracy'] * 100
            metrics['token_accuracy_pct'] = metrics['token_accuracy'] * 100
            metrics['avg_inference_time'] = np.mean(inference_times) if inference_times else 0
            
            print(f"\n{'='*60}")
            print(f"LLM EVALUATION RESULTS")
            print(f"{'='*60}")
            print(f"  Exact Match Accuracy: {metrics['accuracy_pct']:.2f}%")
            print(f"  Token Accuracy:       {metrics['token_accuracy_pct']:.2f}%")
            print(f"  Avg Time:             {metrics['avg_inference_time']:.3f}s")
            print(f"{'='*60}\n")
            
        elif model_type == 'tts':
            # TTS evaluation is mostly perceptual
            # We can measure generation time but quality needs human listening
            print("TTS evaluation is primarily perceptual (requires human listening).")
            print("For automated TTS metrics, use specialized tools like MOS (Mean Opinion Score).")
            metrics = {
                'total_samples': num_samples,
                'note': 'TTS evaluation requires perceptual testing (MOS scores). Use Inference Test for qualitative assessment.',
                'recommendation': 'Listen to generated samples and rate quality manually'
            }
            samples = []
            
        else:
            return {'error': 'Unknown model type'}
    
    except Exception as e:
        import traceback
        print(f"\n[EVALUATION ERROR] {e}")
        traceback.print_exc()
        return {'error': f'Evaluation failed: {str(e)}'}
    
    elapsed = time.time() - start_time
    
    print(f"✓ Evaluation complete in {elapsed:.2f}s\n")
    
    return {
        'model_type': model_type,
        'model_id': model_id or 'deployed',
        'adapter_path': adapter_path or 'base model (no adapter)',
        'test_dataset': test_dataset_path,
        'num_samples': num_samples,
        'total_dataset_size': total_samples,
        'elapsed_seconds': elapsed,
        'metrics': metrics,
        'samples': samples,
        'timestamp': time.time()
    }


def list_trained_models(model_type: str) -> List[Dict[str, Any]]:
    """List available trained model adapters for evaluation"""
    # Check both outputs/training and outputs/adapters
    possible_roots = [
        Path("outputs/training") / model_type,
        Path("outputs/adapters") / model_type
    ]
    
    trained_models = []
    
    for training_root in possible_roots:
        if not training_root.exists():
            continue
        
        for run_dir in training_root.iterdir():
            if not run_dir.is_dir():
                continue
            
            # Check if adapter exists (directly in run_dir or in adapter subdir)
            adapter_paths = [
                run_dir,  # Adapter files directly in run_dir
                run_dir / "adapter"  # Adapter in subdirectory
            ]
            
            adapter_path = None
            for path in adapter_paths:
                if (path / "adapter_config.json").exists():
                    adapter_path = path
                    break
            
            if not adapter_path:
                continue
            
            # Read adapter config to get base model
            try:
                with open(adapter_path / "adapter_config.json", 'r') as f:
                    adapter_config = json.load(f)
                base_model = adapter_config.get('base_model_name_or_path', 'Unknown')
            except:
                base_model = 'Unknown'
            
            # Read training metadata if available
            metadata_path = run_dir / "training_metadata.json"
            metadata = {'base_model': base_model}
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        file_metadata = json.load(f)
                        metadata.update(file_metadata)
                except:
                    pass
            
            # Read final metrics if available
            metrics_path = run_dir / "metrics.json"
            final_metrics = {}
            if metrics_path.exists():
                try:
                    with open(metrics_path, 'r', encoding='utf-8') as f:
                        final_metrics = json.load(f)
                except:
                    pass
            
            trained_models.append({
                'run_id': run_dir.name,
                'adapter_path': str(adapter_path),
                'metadata': metadata,
                'training_metrics': final_metrics
            })
    
    return sorted(trained_models, key=lambda x: x['run_id'], reverse=True)


def list_available_test_datasets(model_type: str) -> List[Dict[str, Any]]:
    """List available test datasets for evaluation"""
    gold_root = Path("outputs/gold") / model_type
    
    if not gold_root.exists():
        return []
    
    datasets = []
    for run_dir in gold_root.iterdir():
        if not run_dir.is_dir():
            continue
        
        # Check if test or val split exists
        has_test = (run_dir / "test").exists()
        has_val = (run_dir / "val").exists()
        
        if has_test or has_val:
            # Read metadata
            metadata_path = run_dir / "gold_metadata.json"
            metadata = {}
            if metadata_path.exists():
                try:
                    with open(metadata_path, 'r', encoding='utf-8') as f:
                        metadata = json.load(f)
                except:
                    pass
            
            datasets.append({
                'run_id': run_dir.name,
                'has_test': has_test,
                'has_val': has_val,
                'metadata': metadata
            })
    
    return sorted(datasets, key=lambda x: x['run_id'], reverse=True)
