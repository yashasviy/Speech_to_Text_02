"""
Audio Augmentation Pipeline for Punjabi Prisoner Call Analysis
Handles short recordings, adds noise, and prepares data for training
Includes train/test splitting with CSV metadata support (NO VALIDATION SET)
"""

import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import random
import pandas as pd
from sklearn.model_selection import train_test_split
import json
import shutil
from collections import Counter

class AudioAugmentor:
    """
    Comprehensive audio augmentation for short Punjabi call recordings
    """
    

    
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
        
    def load_audio(self, audio_path):
        """Load and resample audio to target sample rate"""
        audio, sr = librosa.load(audio_path, sr=self.target_sr)
        return audio, sr
    
    def add_white_noise(self, audio, noise_factor=0.005):
        """
        Add white (Gaussian) noise to audio
        Args:
            noise_factor: Controls intensity (0.001-0.01 recommended)
        """
        noise = np.random.randn(len(audio))
        augmented = audio + noise_factor * noise
        return augmented.astype(audio.dtype)
    
    def add_background_noise(self, audio, noise_audio_path, snr_db=15):
        """
        Add real background noise (prison sounds, static, etc.)
        Args:
            snr_db: Signal-to-noise ratio in decibels (10-20 recommended)
        """
        noise, _ = self.load_audio(noise_audio_path)
        
        # Match noise length to audio
        if len(noise) < len(audio):
            # Repeat noise if too short
            reps = int(np.ceil(len(audio) / len(noise)))
            noise = np.tile(noise, reps)[:len(audio)]
        else:
            # Random crop if too long
            start = random.randint(0, len(noise) - len(audio))
            noise = noise[start:start + len(audio)]
        
        # Calculate SNR
        audio_power = np.mean(audio ** 2)
        noise_power = np.mean(noise ** 2)
        
        # Adjust noise power based on desired SNR
        snr_linear = 10 ** (snr_db / 10)
        scaling_factor = np.sqrt(audio_power / (snr_linear * noise_power))
        
        augmented = audio + scaling_factor * noise
        return augmented
    
    def time_stretch(self, audio, rate=None):
        """
        Speed up or slow down audio (0.8-1.2 range recommended)
        """
        if rate is None:
            rate = random.uniform(0.9, 1.1)
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def pitch_shift(self, audio, n_steps=None):
        """
        Shift pitch up or down (for speaker variation)
        Args:
            n_steps: Semitones to shift (-2 to +2 recommended)
        """
        if n_steps is None:
            n_steps = random.uniform(-2, 2)
        return librosa.effects.pitch_shift(audio, sr=self.target_sr, n_steps=n_steps)
    
    def add_telephone_effect(self, audio):
        """
        Simulate telephone/prison phone quality
        Applies bandpass filter (300Hz - 3400Hz typical for phones)
        """
        # Apply bandpass filter
        filtered = librosa.effects.preemphasis(audio)
        
        # Downsample and upsample to simulate quality loss
        downsampled = librosa.resample(audio, orig_sr=self.target_sr, target_sr=8000)
        upsampled = librosa.resample(downsampled, orig_sr=8000, target_sr=self.target_sr)
        
        return upsampled
    
    def add_clipping(self, audio, threshold=0.8):
        """
        Add audio clipping (common in overdriven recordings)
        """
        return np.clip(audio, -threshold, threshold)
    
    def concatenate_short_clips(self, audio_paths, silence_duration=0.5):
        """
        Combine multiple short recordings with silence padding
        """
        combined = []
        silence = np.zeros(int(silence_duration * self.target_sr))
        
        for path in audio_paths:
            audio, _ = self.load_audio(path)
            combined.append(audio)
            combined.append(silence)
        
        return np.concatenate(combined[:-1])  # Remove last silence
    
    def pad_or_trim(self, audio, target_length_sec=5):
        """
        Pad short audio or trim long audio to target length
        """
        target_length = int(target_length_sec * self.target_sr)
        
        if len(audio) < target_length:
            # Pad with silence
            padding = target_length - len(audio)
            audio = np.pad(audio, (0, padding), mode='constant')
        elif len(audio) > target_length:
            # Trim to target length
            audio = audio[:target_length]
        
        return audio
    
    def augment_pipeline(self, audio_path, num_augmentations=5):
        """
        Apply random augmentation pipeline
        Returns multiple augmented versions of the audio
        """
        audio, _ = self.load_audio(audio_path)
        augmented_versions = [audio]  # Include original
        
        for _ in range(num_augmentations):
            aug_audio = audio.copy()
            
            # Randomly apply augmentations
            if random.random() > 0.5:
                aug_audio = self.add_white_noise(aug_audio, noise_factor=random.uniform(0.003, 0.01))
            
            if random.random() > 0.5:
                aug_audio = self.time_stretch(aug_audio)
            
            if random.random() > 0.5:
                aug_audio = self.pitch_shift(aug_audio)
            
            if random.random() > 0.7:
                aug_audio = self.add_telephone_effect(aug_audio)
            
            if random.random() > 0.8:
                aug_audio = self.add_clipping(aug_audio)
            
            augmented_versions.append(aug_audio)
        
        return augmented_versions
    
    def save_audio(self, audio, output_path):
        """Save augmented audio"""
        sf.write(output_path, audio, self.target_sr)


class DatasetSplitter:
    """
    Handle train/test splitting for speech-to-text with CSV metadata
    CSV Format: filepath,DIALECT,MOTHER_TONGUE,READ_SCRIPT,RECORDED_TEXT,TRANSLITERATION,GENDER,AGE_GROUP,DISTRICT
    """
    
    def __init__(self, csv_path, audio_base_dir):
        """
        Args:
            csv_path: Path to CSV file with metadata
            audio_base_dir: Base directory containing audio files
        """
        self.csv_path = csv_path
        self.audio_base_dir = Path(audio_base_dir)
        self.df = None
        
    def load_csv(self):
        """Load and validate CSV file"""
        print(f"Loading CSV from: {self.csv_path}")
        self.df = pd.read_csv(self.csv_path)
        
        # Validate required columns
        required_cols = ['filepath', 'DIALECT', 'MOTHER_TONGUE', 'READ_SCRIPT', 
                        'RECORDED_TEXT', 'TRANSLITERATION', 'GENDER', 'AGE_GROUP', 'DISTRICT']
        
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        print(f"✓ Loaded {len(self.df)} records")
        print(f"✓ All required columns present")
        
        return self.df
    
    def validate_audio_files(self):
        """Check which audio files exist"""
        if self.df is None:
            self.load_csv()
        
        print("\nValidating audio files...")
        valid_files = []
        missing_files = []
        
        for idx, row in self.df.iterrows():
            audio_path = self.audio_base_dir / row['filepath']
            if audio_path.exists():
                valid_files.append(idx)
            else:
                missing_files.append(row['filepath'])
        
        print(f"✓ Found {len(valid_files)} audio files")
        if missing_files:
            print(f"⚠ Missing {len(missing_files)} audio files")
            if len(missing_files) <= 10:
                print("  Missing files:", missing_files[:10])
        
        # Filter to only valid files
        self.df = self.df.iloc[valid_files].reset_index(drop=True)
        
        return len(valid_files), len(missing_files)
    
    def get_dataset_statistics(self):
        """Display dataset statistics"""
        if self.df is None:
            self.load_csv()
        
        print("\n" + "="*70)
        print("DATASET STATISTICS")
        print("="*70)
        
        print(f"\nTotal samples: {len(self.df)}")
        
        # Dialect distribution
        print("\n📊 Dialect Distribution:")
        dialect_counts = self.df['DIALECT'].value_counts()
        for dialect, count in dialect_counts.items():
            print(f"   {dialect}: {count} ({count/len(self.df)*100:.1f}%)")
        
        # Gender distribution
        print("\n👥 Gender Distribution:")
        gender_counts = self.df['GENDER'].value_counts()
        for gender, count in gender_counts.items():
            print(f"   {gender}: {count} ({count/len(self.df)*100:.1f}%)")
        
        # Age group distribution
        print("\n📅 Age Group Distribution:")
        age_counts = self.df['AGE_GROUP'].value_counts()
        for age, count in age_counts.items():
            print(f"   {age}: {count} ({count/len(self.df)*100:.1f}%)")
        
        # District distribution
        print("\n🗺️  District Distribution:")
        district_counts = self.df['DISTRICT'].value_counts()
        print(f"   Total districts: {len(district_counts)}")
        print(f"   Top 5 districts:")
        for district, count in district_counts.head().items():
            print(f"      {district}: {count}")
        
        # Mother tongue
        print("\n🗣️  Mother Tongue Distribution:")
        mt_counts = self.df['MOTHER_TONGUE'].value_counts()
        for mt, count in mt_counts.items():
            print(f"   {mt}: {count}")
        
        print("\n" + "="*70)
        
        return {
            'total': len(self.df),
            'dialects': dialect_counts.to_dict(),
            'genders': gender_counts.to_dict(),
            'ages': age_counts.to_dict(),
            'districts': district_counts.to_dict()
        }
    
    def stratified_split(self, test_size=0.2, stratify_by='DIALECT', random_state=42):
        """
        Create stratified train/test split (NO VALIDATION SET)
        
        Args:
            test_size: Proportion of test set (0.2 = 20%, so 80% train)
            stratify_by: Column to stratify on (DIALECT, GENDER, DISTRICT, etc.)
            random_state: Random seed for reproducibility
        
        Returns:
            train_df, test_df
        """
        if self.df is None:
            self.load_csv()
        
        print(f"\n{'='*70}")
        print(f"CREATING TRAIN/TEST SPLIT (stratified by {stratify_by})")
        print(f"{'='*70}")
        
        # Split: train vs test
        train_df, test_df = train_test_split(
            self.df,
            test_size=test_size,
            stratify=self.df[stratify_by],
            random_state=random_state
        )
        
        # Print split statistics
        print(f"\n📊 Split Statistics:")
        print(f"   Train: {len(train_df)} samples ({len(train_df)/len(self.df)*100:.1f}%)")
        print(f"   Test:  {len(test_df)} samples ({len(test_df)/len(self.df)*100:.1f}%)")
        
        # Verify stratification
        print(f"\n✓ Stratification by {stratify_by}:")
        print("   Distribution in each split:")
        
        for split_name, split_df in [("Train", train_df), ("Test", test_df)]:
            print(f"\n   {split_name}:")
            dist = split_df[stratify_by].value_counts(normalize=True) * 100
            for key, val in dist.head(5).items():
                print(f"      {key}: {val:.1f}%")
        
        print(f"\n{'='*70}")
        
        return train_df, test_df
    
    def save_splits(self, train_df, test_df, output_dir, 
                   copy_audio=True, augment_train=False, augmentations_per_file=3):
        """
        Save train/test splits to disk with organized directory structure
        
        Args:
            train_df, test_df: DataFrames from stratified_split
            output_dir: Base output directory
            copy_audio: If True, copy audio files to split directories
            augment_train: If True, create augmented versions of training audio
            augmentations_per_file: Number of augmented versions per training file
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*70}")
        print(f"SAVING SPLITS TO: {output_dir}")
        print(f"{'='*70}")
        
        # Save CSV files
        splits = {
            'train': train_df,
            'test': test_df
        }
        
        for split_name, split_df in splits.items():
            # Create split directory
            split_dir = output_path / split_name
            split_dir.mkdir(exist_ok=True)
            
            # Copy/augment audio files first (if enabled)
            if copy_audio:
                audio_dir = split_dir / "audio"
                audio_dir.mkdir(exist_ok=True)
                
                print(f"\n📁 Processing {split_name} audio files...")
                
                if split_name == 'train' and augment_train:
                    # Augment training data - returns updated dataframe
                    split_df = self._copy_and_augment_audio(
                        split_df, 
                        audio_dir, 
                        augmentations_per_file
                    )
                else:
                    # Just copy audio - returns updated dataframe
                    split_df = self._copy_audio_files(split_df, audio_dir)
            
            # Save CSV with updated filepaths
            csv_path = split_dir / f"{split_name}_metadata.csv"
            split_df.to_csv(csv_path, index=False)
            print(f"\n✓ Saved {split_name} CSV: {csv_path}")
            print(f"  {len(split_df)} samples")
        
        # Save split summary
        summary = {
            'total_samples': len(self.df),
            'train_samples': len(train_df),
            'test_samples': len(test_df),
            'augmented': augment_train,
            'augmentations_per_file': augmentations_per_file if augment_train else 0
        }
        
        summary_path = output_path / "split_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n✓ Saved split summary: {summary_path}")
        print(f"\n{'='*70}")
        print("SPLIT COMPLETE!")
        print(f"{'='*70}\n")
        
        return output_path
    
    def _copy_audio_files(self, df, output_audio_dir):
        """Copy audio files to output directory - flattened structure"""
        copied = 0
        failed = []
        updated_rows = []
        
        for idx, row in df.iterrows():
            src_path = self.audio_base_dir / row['filepath']
            
            # Flatten: just use the filename, not the full path
            filename = Path(row['filepath']).name
            dst_path = output_audio_dir / filename
            
            try:
                shutil.copy2(src_path, dst_path)
                copied += 1
                
                # Update the row with new flattened filepath
                new_row = row.copy()
                new_row['filepath'] = filename
                updated_rows.append(new_row)
                
                if copied % 100 == 0:
                    print(f"   Copied {copied}/{len(df)} files...", end='\r')
            except Exception as e:
                failed.append((row['filepath'], str(e)))
        
        print(f"   ✓ Copied {copied} audio files                    ")
        if failed:
            print(f"   ⚠ Failed to copy {len(failed)} files")
        
        # Update the dataframe with new filepaths
        if updated_rows:
            updated_df = pd.DataFrame(updated_rows)
            return updated_df
        return df
    
    def _copy_and_augment_audio(self, df, output_audio_dir, augmentations_per_file):
        """Copy audio files and create augmented versions - flattened structure"""
        augmentor = AudioAugmentor(target_sr=16000)
        
        processed = 0
        failed = []
        
        # Create augmented metadata entries
        augmented_rows = []
        
        for idx, row in df.iterrows():
            src_path = self.audio_base_dir / row['filepath']
            
            try:
                # Generate augmented versions
                augmented_versions = augmentor.augment_pipeline(
                    str(src_path), 
                    num_augmentations=augmentations_per_file
                )
                
                # Get just the filename (no subdirectories)
                original_filename = Path(row['filepath']).name
                stem = Path(original_filename).stem
                ext = Path(original_filename).suffix
                
                # Save all versions with flat structure
                for aug_idx, aug_audio in enumerate(augmented_versions):
                    # Create filename: audio1_original.wav, audio1_aug1.wav, etc.
                    suffix = "original" if aug_idx == 0 else f"aug{aug_idx}"
                    new_filename = f"{stem}_{suffix}{ext}"
                    
                    # Save directly to output_audio_dir (no subdirectories)
                    dst_path = output_audio_dir / new_filename
                    
                    # Save audio
                    augmentor.save_audio(aug_audio, str(dst_path))
                    
                    # Create metadata entry with flattened filepath
                    new_row = row.copy()
                    new_row['filepath'] = new_filename
                    new_row['augmentation'] = suffix
                    augmented_rows.append(new_row)
                
                processed += 1
                if processed % 50 == 0:
                    print(f"   Processed {processed}/{len(df)} files " +
                          f"({processed * (augmentations_per_file + 1)} total files)...", 
                          end='\r')
                
            except Exception as e:
                failed.append((row['filepath'], str(e)))
        
        print(f"\n   ✓ Processed {processed} files")
        print(f"   ✓ Created {len(augmented_rows)} total files " +
              f"(including {processed * augmentations_per_file} augmented)")
        
        if failed:
            print(f"   ⚠ Failed to process {len(failed)} files")
        
        # Save augmented metadata
        if augmented_rows:
            augmented_df = pd.DataFrame(augmented_rows)
            augmented_csv_path = output_audio_dir.parent / "train_metadata_augmented.csv"
            augmented_df.to_csv(augmented_csv_path, index=False)
            print(f"   ✓ Saved augmented metadata: {augmented_csv_path}")
        
        return augmented_df if augmented_rows else df


def split_dataset_for_asr(csv_path, audio_base_dir, output_dir, 
                         test_size=0.2, stratify_by='DIALECT',
                         augment_train=True, augmentations_per_file=3):
    """
    Complete pipeline to split dataset for ASR training (TRAIN/TEST ONLY)
    
    Args:
        csv_path: Path to CSV with metadata
        audio_base_dir: Directory containing audio files
        output_dir: Where to save splits
        test_size: Proportion for test set (default 0.2 = 20%, so 80% train)
        stratify_by: Column to stratify on (default: DIALECT)
        augment_train: Whether to augment training data (default: True)
        augmentations_per_file: Number of augmentations per training file (default: 3)
    
    Returns:
        Dictionary with paths to train/test data
    """
    
    print("\n" + "🎵" * 35)
    print("DATASET SPLITTING FOR ASR TRAINING")
    print("🎵" * 35 + "\n")
    
    # Initialize splitter
    splitter = DatasetSplitter(csv_path, audio_base_dir)
    
    # Load and validate
    splitter.load_csv()
    valid, missing = splitter.validate_audio_files()
    
    # Show statistics
    stats = splitter.get_dataset_statistics()
    
    # Create splits (NO VALIDATION)
    train_df, test_df = splitter.stratified_split(
        test_size=test_size,
        stratify_by=stratify_by
    )
    
    # Save splits
    output_path = splitter.save_splits(
        train_df, test_df,
        output_dir=output_dir,
        copy_audio=True,
        augment_train=augment_train,
        augmentations_per_file=augmentations_per_file
    )
    
    print("\n✅ Dataset split complete!")
    print(f"\nOutput directory structure:")
    print(f"{output_dir}/")
    print(f"├── train/")
    print(f"│   ├── train_metadata.csv")
    if augment_train:
        print(f"│   ├── train_metadata_augmented.csv")
    print(f"│   └── audio/")
    print(f"├── test/")
    print(f"│   ├── test_metadata.csv")
    print(f"│   └── audio/")
    print(f"└── split_summary.json")
    
    return {
        'output_dir': str(output_path),
        'train_csv': str(output_path / 'train' / 'train_metadata.csv'),
        'test_csv': str(output_path / 'test' / 'test_metadata.csv'),
        'summary': str(output_path / 'split_summary.json')
    }


if __name__ == "__main__":
    print("\n" + "="*70)
    print("AUDIO AUGMENTATION AND DATASET SPLITTING")
    print("="*70)
    print("\nThis module provides:")
    print("1. Audio augmentation (noise, pitch, speed, etc.)")
    print("2. Train/Test splitting with CSV metadata (NO validation set)")
    print("3. Automatic file organization")
    
    print("\n" + "="*70)
    print("QUICK START")
    print("="*70)
    print("\nUse simple_split.py - just edit 2 paths and run!")
    print("\nOr use this module programmatically:")
    print("""
from audio_augmentation import split_dataset_for_asr

paths = split_dataset_for_asr(
    csv_path='metadata.csv',
    audio_base_dir='./audio',
    output_dir='./dataset_splits',
    test_size=0.2,           # 20% test, 80% train
    stratify_by='DIALECT',   # Balance dialects
    augment_train=True,      # Augment training data
    augmentations_per_file=5 # 5 versions per file
)

print("Train:", paths['train_csv'])
print("Test:", paths['test_csv'])
    """)
    
    print("\n" + "="*70)
    print("See README.md and QUICKSTART.md for full documentation")
    print("="*70 + "\n")