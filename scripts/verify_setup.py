#!/usr/bin/env python3
"""
Quick setup verification for Hinglish Chatbot
Checks all dependencies and data before running pipeline
"""

import sys
import os
from pathlib import Path
import importlib
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SetupVerifier:
    """Verify complete setup before running pipeline"""
    
    def __init__(self):
        self.project_root = Path("e:/BB proj/hinglish-ecommerce-chatbot")
        self.data_dir = Path("e:/BB proj/data")
        
    def check_python_version(self) -> bool:
        """Check Python version"""
        logger.info("🐍 Checking Python version...")
        
        version = sys.version_info
        if version.major >= 3 and version.minor >= 8:
            logger.info(f"✅ Python {version.major}.{version.minor}.{version.micro}")
            return True
        else:
            logger.error(f"❌ Python {version.major}.{version.minor} - Need Python 3.8+")
            return False
    
    def check_dependencies(self) -> bool:
        """Check required Python packages"""
        logger.info("📦 Checking dependencies...")
        
        required_packages = [
            'torch',
            'transformers', 
            'sklearn',
            'pandas',
            'numpy',
            'tqdm'
        ]
        
        missing = []
        for package in required_packages:
            try:
                importlib.import_module(package)
                logger.info(f"✅ {package}")
            except ImportError:
                logger.error(f"❌ {package}")
                missing.append(package)
        
        if missing:
            logger.error(f"Missing packages: {missing}")
            logger.info("Install with: pip install torch transformers scikit-learn pandas numpy tqdm")
            return False
        
        # Check PyTorch version
        try:
            import torch
            torch_version = torch.__version__
            logger.info(f"🔥 PyTorch: {torch_version}")
            
            # Check CUDA availability
            if torch.cuda.is_available():
                logger.info(f"⚡ CUDA available: {torch.cuda.get_device_name()}")
            else:
                logger.info("💻 Using CPU (CUDA not available)")
                
        except Exception as e:
            logger.warning(f"⚠️  PyTorch check failed: {e}")
        
        return True
    
    def check_project_structure(self) -> bool:
        """Check project directory structure"""
        logger.info("📁 Checking project structure...")
        
        required_dirs = [
            "src",
            "src/preprocessing", 
            "src/training",
            "src/inference",
            "scripts",
            "models"
        ]
        
        required_files = [
            "src/preprocessing/process_all_data.py",
            "src/training/train_model.py",
            "src/inference/model_inference.py",
            "scripts/run_complete_pipeline.py"
        ]
        
        # Check directories
        for dir_path in required_dirs:
            full_path = self.project_root / dir_path
            if full_path.exists():
                logger.info(f"✅ {dir_path}/")
            else:
                logger.error(f"❌ {dir_path}/")
                return False
        
        # Check files
        for file_path in required_files:
            full_path = self.project_root / file_path
            if full_path.exists():
                logger.info(f"✅ {file_path}")
            else:
                logger.error(f"❌ {file_path}")
                return False
        
        return True
    
    def check_data_files(self) -> bool:
        """Check data files"""
        logger.info("📊 Checking data files...")
        
        if not self.data_dir.exists():
            logger.error(f"❌ Data directory not found: {self.data_dir}")
            return False
        
        required_files = [
            "Human Annotated Data/train.tsv",
            "Human Annotated Data/test.tsv",
            "Human Annotated Data/validation.tsv",
            "Synthetically Generated Data/train.tsv",
            "Reviews.csv",
            "Womens Clothing E-Commerce Reviews.csv",
            "IMDB Dataset.csv"
        ]
        
        missing_files = []
        total_size = 0
        
        for file_path in required_files:
            full_path = self.data_dir / file_path
            if full_path.exists():
                size_mb = full_path.stat().st_size / (1024 * 1024)
                total_size += size_mb
                logger.info(f"✅ {file_path} ({size_mb:.1f} MB)")
            else:
                logger.error(f"❌ {file_path}")
                missing_files.append(file_path)
        
        if missing_files:
            logger.error(f"Missing {len(missing_files)} data files")
            return False
        
        logger.info(f"📈 Total data size: {total_size:.1f} MB")
        return True
    
    def estimate_training_time(self) -> None:
        """Estimate training time based on system"""
        logger.info("⏱️  Training time estimation...")
        
        try:
            import torch
            
            # Check available memory
            if torch.cuda.is_available():
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                logger.info(f"🔥 GPU Memory: {gpu_memory:.1f} GB")
                
                if gpu_memory >= 8:
                    logger.info("⚡ Estimated training time: 5-15 minutes")
                elif gpu_memory >= 4:
                    logger.info("⚡ Estimated training time: 10-25 minutes") 
                else:
                    logger.info("⚡ Estimated training time: 15-35 minutes")
            else:
                logger.info("💻 CPU training estimated: 20-45 minutes")
                
        except Exception as e:
            logger.warning(f"⚠️  Could not estimate training time: {e}")
    
    def run_verification(self) -> bool:
        """Run complete verification"""
        
        print("🔍 Hinglish Chatbot - Setup Verification")
        print("=" * 50)
        
        checks = [
            ("Python Version", self.check_python_version),
            ("Dependencies", self.check_dependencies),
            ("Project Structure", self.check_project_structure),
            ("Data Files", self.check_data_files)
        ]
        
        all_passed = True
        
        for check_name, check_func in checks:
            print(f"\n🔄 {check_name}...")
            if not check_func():
                all_passed = False
                logger.error(f"❌ {check_name} check failed")
            else:
                logger.info(f"✅ {check_name} check passed")
        
        if all_passed:
            print("\n" + "=" * 50)
            print("🎉 ALL CHECKS PASSED!")
            print("=" * 50)
            
            self.estimate_training_time()
            
            print("\n✅ Ready to run pipeline!")
            print("Run: python scripts/run_complete_pipeline.py")
            print("Or:  start_pipeline.bat")
            
        else:
            print("\n" + "=" * 50)
            print("❌ SETUP INCOMPLETE")
            print("=" * 50)
            print("Please fix the issues above before running pipeline")
        
        return all_passed

def main():
    """Main verification"""
    
    verifier = SetupVerifier()
    success = verifier.run_verification()
    
    if success:
        print("\n🚀 Ready to train your Hinglish chatbot!")
        sys.exit(0)
    else:
        print("\n🔧 Please complete setup first")
        sys.exit(1)

if __name__ == "__main__":
    main()
