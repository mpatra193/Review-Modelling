"""
Main Script for Topic Modeling on Product Reviews
================================================
This script orchestrates the entire topic modeling pipeline:
1. Load and preprocess data
2. Train topic models
3. Evaluate and visualize results
4. Save outputs and generate reports

Usage:
    python main.py
    
Configure settings in config/config.yaml or modify parameters below.
"""

import os
import sys
import yaml
import pandas as pd
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.text_preprocessor import TextPreprocessor, load_and_preprocess_reviews
from modeling.topic_model import TopicModeler, SklearnTopicModeler
from utils.helpers import DataLoader, ResultsSaver, Visualizer, ModelEvaluator, create_project_report


class TopicModelingPipeline:
    """
    Complete pipeline for topic modeling on product reviews.
    """
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Initialize the pipeline with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self.load_config(config_path)
        self.setup_directories()
        
        # Initialize components
        self.preprocessor = TextPreprocessor(
            min_word_length=self.config['preprocessing']['min_word_length'],
            min_doc_length=self.config['preprocessing']['min_doc_length']
        )
        self.topic_modeler = TopicModeler(random_state=self.config['model']['random_state'])
        self.data_loader = DataLoader()
        self.results_saver = ResultsSaver()
        self.visualizer = Visualizer()
        self.evaluator = ModelEvaluator()
        
        # Data storage
        self.raw_data = None
        self.processed_texts = None
        self.tokenized_docs = None
        self.corpus = None
        self.dictionary = None
        self.topics_summary = None
        self.doc_topics = None
    
    def load_config(self, config_path: str) -> dict:
        """
        Load configuration from YAML file or return default config.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Configuration dictionary
        """
        if os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    return yaml.safe_load(f)
            except Exception as e:
                print(f"Error loading config file: {e}")
        
        # Default configuration
        return {
            'data': {
                'file_path': 'data/raw/reviews.csv',
                'text_column': 'review_text',
                'sample_size': None,
                'use_sample_data': True
            },
            'preprocessing': {
                'min_word_length': 3,
                'min_doc_length': 10,
                'min_word_count': 5
            },
            'model': {
                'num_topics': 5,
                'find_optimal_topics': True,
                'min_topics': 2,
                'max_topics': 15,
                'random_state': 42,
                'alpha': 'auto',
                'beta': 'auto',
                'iterations': 1000,
                'passes': 20
            },
            'output': {
                'save_model': True,
                'save_visualizations': True,
                'save_results': True,
                'generate_report': True
            }
        }
    
    def setup_directories(self):
        """Create necessary directories if they don't exist."""
        directories = [
            'data/raw', 'data/processed', 'models', 'results/topics', 
            'results/plots', 'visualization', 'config'
        ]
        
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory)
                print(f"Created directory: {directory}")
    
    def load_data(self):
        """Load and prepare data for processing."""
        print("=" * 80)
        print("STEP 1: LOADING DATA")
        print("=" * 80)
        
        if self.config['data']['use_sample_data']:
            print("Creating sample dataset...")
            self.raw_data = self.data_loader.create_sample_dataset(
                num_reviews=1000,
                save_path='data/raw/sample_reviews.csv'
            )
        else:
            file_path = self.config['data']['file_path']
            if not os.path.exists(file_path):
                print(f"Data file not found: {file_path}")
                print("Creating sample dataset instead...")
                self.raw_data = self.data_loader.create_sample_dataset(
                    num_reviews=1000,
                    save_path='data/raw/sample_reviews.csv'
                )
            else:
                self.raw_data = self.data_loader.load_amazon_reviews(
                    file_path=file_path,
                    sample_size=self.config['data']['sample_size']
                )
        
        print(f"Loaded {len(self.raw_data)} reviews")
        print(f"Data shape: {self.raw_data.shape}")
        print("\nSample review:")
        print(self.raw_data[self.config['data']['text_column']].iloc[0])
        print("\n" + "=" * 80)
    
    def preprocess_data(self):
        """Preprocess the loaded data."""
        print("\nSTEP 2: PREPROCESSING DATA")
        print("=" * 80)
        
        # Extract text column
        reviews = self.raw_data[self.config['data']['text_column']].dropna().tolist()
        print(f"Processing {len(reviews)} reviews...")
        
        # Preprocess texts
        self.processed_texts, self.tokenized_docs = self.preprocessor.preprocess_documents(reviews)
        
        # Create corpus and dictionary
        self.corpus, self.dictionary = self.preprocessor.create_bow_corpus(
            self.tokenized_docs,
            min_count=self.config['preprocessing']['min_word_count']
        )
        
        # Save processed data
        processed_df = pd.DataFrame({
            'processed_text': self.processed_texts,
            'token_count': [len(tokens) for tokens in self.tokenized_docs]
        })
        processed_df.to_csv('data/processed/processed_reviews.csv', index=False)
        
        print(f"Preprocessing completed:")
        print(f"- Original reviews: {len(reviews)}")
        print(f"- After preprocessing: {len(self.processed_texts)}")
        print(f"- Vocabulary size: {len(self.dictionary)}")
        print(f"- Average tokens per document: {np.mean([len(tokens) for tokens in self.tokenized_docs]):.1f}")
        print("\n" + "=" * 80)
    
    def train_model(self):
        """Train the topic model."""
        print("\nSTEP 3: TRAINING TOPIC MODEL")
        print("=" * 80)
        
        if self.config['model']['find_optimal_topics']:
            print("Finding optimal number of topics...")
            optimization_results = self.topic_modeler.find_optimal_topics(
                corpus=self.corpus,
                dictionary=self.dictionary,
                tokenized_docs=self.tokenized_docs,
                min_topics=self.config['model']['min_topics'],
                max_topics=self.config['model']['max_topics']
            )
            
            # Plot coherence scores
            if self.config['output']['save_visualizations']:
                self.visualizer.plot_coherence_scores(
                    optimization_results['topic_range'],
                    optimization_results['coherence_scores'],
                    save_path='results/plots/coherence_scores.png'
                )
        
        else:
            # Train with specified number of topics
            self.topic_modeler.train_lda_model(
                corpus=self.corpus,
                dictionary=self.dictionary,
                tokenized_docs=self.tokenized_docs,
                num_topics=self.config['model']['num_topics'],
                alpha=self.config['model']['alpha'],
                beta=self.config['model']['beta'],
                iterations=self.config['model']['iterations'],
                passes=self.config['model']['passes']
            )
        
        # Calculate coherence score
        coherence_score = self.topic_modeler.calculate_coherence_score()
        
        print(f"Model training completed!")
        print(f"Final coherence score: {coherence_score:.4f}")
        print("\n" + "=" * 80)
    
    def analyze_results(self):
        """Analyze and extract topic modeling results."""
        print("\nSTEP 4: ANALYZING RESULTS")
        print("=" * 80)
        
        # Get topics summary
        self.topics_summary = self.topic_modeler.get_topics_summary(num_words=10)
        
        # Print topics
        self.topic_modeler.print_topics_summary(num_words=10)
        
        # Get document topics
        self.doc_topics = self.topic_modeler.get_document_topics(min_probability=0.1)
        
        # Calculate quality metrics
        metrics = self.evaluator.get_topic_quality_metrics(
            self.topic_modeler.lda_model,
            self.corpus,
            self.dictionary,
            self.tokenized_docs
        )
        
        # Print evaluation report
        self.evaluator.print_evaluation_report(metrics, self.topics_summary)
        
        print("\n" + "=" * 80)
        return metrics
    
    def create_visualizations(self):
        """Create and save visualizations."""
        print("\nSTEP 5: CREATING VISUALIZATIONS")
        print("=" * 80)
        
        if not self.config['output']['save_visualizations']:
            print("Visualization saving disabled in config.")
            return
        
        # Create word clouds
        print("Creating topic word clouds...")
        self.topic_modeler.create_topic_wordclouds(
            save_dir='results/plots'
        )
        
        # Create interactive visualization
        print("Creating interactive topic visualization...")
        self.topic_modeler.create_topic_visualization(
            save_path='visualization/topic_visualization.html'
        )
        
        # Create topic distribution plot
        print("Creating topic distribution plot...")
        self.visualizer.plot_topic_distribution(
            self.doc_topics,
            self.topic_modeler.num_topics,
            save_path='results/plots/topic_distribution.png'
        )
        
        # Create topic-word heatmap
        print("Creating topic-word heatmap...")
        self.visualizer.plot_topic_words_heatmap(
            self.topics_summary,
            save_path='results/plots/topic_heatmap.png'
        )
        
        print("Visualizations created successfully!")
        print("\n" + "=" * 80)
    
    def save_results(self, metrics: dict):
        """Save all results and generate reports."""
        print("\nSTEP 6: SAVING RESULTS")
        print("=" * 80)
        
        if not self.config['output']['save_results']:
            print("Results saving disabled in config.")
            return
        
        # Save topics to CSV and JSON
        self.results_saver.save_topics_to_csv(
            self.topics_summary,
            'results/topics/topics_summary.csv'
        )
        
        self.results_saver.save_topics_to_json(
            self.topics_summary,
            'results/topics/topics_summary.json'
        )
        
        # Save document topics
        doc_ids = [f'doc_{i:06d}' for i in range(len(self.doc_topics))]
        self.results_saver.save_document_topics(
            self.doc_topics,
            'results/topics/document_topics.csv',
            doc_ids=doc_ids
        )
        
        # Save model
        if self.config['output']['save_model']:
            self.topic_modeler.save_model('models', 'lda_model')
        
        # Generate comprehensive report
        if self.config['output']['generate_report']:
            report = create_project_report(
                self.topics_summary,
                metrics,
                save_path='results/project_report.md'
            )
            print("Project report generated!")
        
        print("All results saved successfully!")
        print("\n" + "=" * 80)
    
    def run_complete_pipeline(self):
        """Execute the complete topic modeling pipeline."""
        start_time = datetime.now()
        
        print("TOPIC MODELING PIPELINE STARTED")
        print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 80)
        
        try:
            # Execute pipeline steps
            self.load_data()
            self.preprocess_data()
            self.train_model()
            metrics = self.analyze_results()
            self.create_visualizations()
            self.save_results(metrics)
            
            # Pipeline completed successfully
            end_time = datetime.now()
            duration = end_time - start_time
            
            print("\nPIPELINE COMPLETED SUCCESSFULLY!")
            print("=" * 80)
            print(f"Start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"End time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"Total duration: {duration}")
            
            print("\nGenerated files:")
            print("- data/processed/processed_reviews.csv")
            print("- models/lda_model.model (and related files)")
            print("- results/topics/topics_summary.csv")
            print("- results/topics/document_topics.csv")
            print("- results/plots/ (various visualizations)")
            print("- visualization/topic_visualization.html")
            print("- results/project_report.md")
            
            print("\nNext steps:")
            print("1. Review the project report: results/project_report.md")
            print("2. Explore interactive visualization: visualization/topic_visualization.html")
            print("3. Analyze topic distributions in: results/topics/")
            print("4. Check visualizations in: results/plots/")
            
        except Exception as e:
            print(f"\nPIPELINE FAILED WITH ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
        
        return True


def create_sample_config():
    """Create a sample configuration file."""
    config = {
        'data': {
            'file_path': 'data/raw/reviews.csv',
            'text_column': 'review_text',
            'sample_size': None,  # Set to number for sampling, None for all data
            'use_sample_data': True  # Set to False to use your own data
        },
        'preprocessing': {
            'min_word_length': 3,
            'min_doc_length': 10,
            'min_word_count': 5
        },
        'model': {
            'num_topics': 5,
            'find_optimal_topics': True,  # Set to False to use fixed num_topics
            'min_topics': 2,
            'max_topics': 15,
            'random_state': 42,
            'alpha': 'auto',
            'beta': 'auto',
            'iterations': 1000,
            'passes': 20
        },
        'output': {
            'save_model': True,
            'save_visualizations': True,
            'save_results': True,
            'generate_report': True
        }
    }
    
    # Create config directory and file
    if not os.path.exists('config'):
        os.makedirs('config')
    
    with open('config/config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
    
    print("Sample configuration created: config/config.yaml")
    print("You can modify this file to customize the pipeline settings.")


if __name__ == "__main__":
    # Import required libraries
    import numpy as np
    
    print("Topic Modeling Pipeline")
    print("=" * 50)
    
    # Create sample config if it doesn't exist
    if not os.path.exists('config/config.yaml'):
        create_sample_config()
    
    # Initialize and run pipeline
    pipeline = TopicModelingPipeline()
    success = pipeline.run_complete_pipeline()
    
    if success:
        print("\n✅ Pipeline completed successfully!")
        print("\n📊 Check your results in:")
        print("   - results/project_report.md")
        print("   - visualization/topic_visualization.html")
        print("   - results/plots/")
    else:
        print("\n❌ Pipeline failed. Check the error messages above.")