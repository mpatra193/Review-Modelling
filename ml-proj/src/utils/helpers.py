"""
Helper Utilities for Topic Modeling Project
==========================================
This module contains utility functions for data loading, saving, visualization,
and evaluation of topic modeling results.
"""

import os
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class DataLoader:
    """
    Utility class for loading different types of datasets for topic modeling.
    """
    
    @staticmethod
    def load_amazon_reviews(file_path: str, sample_size: int = None) -> pd.DataFrame:
        """
        Load Amazon product reviews from CSV file.
        
        Args:
            file_path: Path to CSV file
            sample_size: Number of reviews to sample (None for all)
            
        Returns:
            DataFrame with reviews data
        """
        print(f"Loading Amazon reviews from: {file_path}")
        
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} reviews")
            
            # Standard column name mapping
            column_mapping = {
                'reviewText': 'review_text',
                'review': 'review_text',
                'text': 'review_text',
                'comment': 'review_text',
                'overall': 'rating',
                'score': 'rating',
                'rating': 'rating'
            }
            
            # Rename columns if they match standard names
            for old_name, new_name in column_mapping.items():
                if old_name in df.columns and new_name not in df.columns:
                    df = df.rename(columns={old_name: new_name})
            
            # Sample if requested
            if sample_size and sample_size < len(df):
                df = df.sample(n=sample_size, random_state=42)
                print(f"Sampled {len(df)} reviews")
            
            return df
            
        except Exception as e:
            print(f"Error loading file: {e}")
            return pd.DataFrame()
    
    @staticmethod
    def create_sample_dataset(num_reviews: int = 1000, save_path: str = None) -> pd.DataFrame:
        """
        Create a sample dataset for testing purposes.
        
        Args:
            num_reviews: Number of sample reviews to generate
            save_path: Path to save the sample dataset (optional)
            
        Returns:
            DataFrame with sample reviews
        """
        print(f"Creating sample dataset with {num_reviews} reviews...")
        
        # Sample review templates
        positive_templates = [
            "Great product! Excellent quality and fast delivery. Highly recommend this item.",
            "Amazing value for money. Works perfectly and looks fantastic. Will buy again.",
            "Outstanding customer service. Product arrived quickly and works as described.",
            "Perfect quality! Easy to use and great features. Very satisfied with purchase.",
            "Excellent build quality. Fast shipping and great packaging. Five stars!"
        ]
        
        negative_templates = [
            "Poor quality product. Arrived damaged and doesn't work properly. Very disappointed.",
            "Terrible experience. Item broke after few days. Waste of money and time.",
            "Bad quality control. Product looks cheap and feels flimsy. Would not recommend.",
            "Overpriced for the quality. Many better alternatives available. Save your money.",
            "Slow delivery and poor packaging. Item arrived damaged and unusable."
        ]
        
        neutral_templates = [
            "Decent product for the price. Works as expected but nothing special.",
            "Average quality item. Does the job but could be better. Okay purchase.",
            "Fair product. Some good features but also some limitations. Mixed feelings.",
            "Standard quality. Matches description but not outstanding. Acceptable purchase.",
            "Good enough for basic use. Simple design and functionality. Gets the job done."
        ]
        
        # Product categories
        categories = ['Electronics', 'Books', 'Clothing', 'Home & Kitchen', 'Sports', 'Toys']
        
        # Generate sample data
        reviews_data = []
        np.random.seed(42)
        
        for i in range(num_reviews):
            # Choose sentiment and template
            sentiment = np.random.choice(['positive', 'negative', 'neutral'], p=[0.5, 0.3, 0.2])
            
            if sentiment == 'positive':
                review_text = np.random.choice(positive_templates)
                rating = np.random.choice([4, 5], p=[0.3, 0.7])
            elif sentiment == 'negative':
                review_text = np.random.choice(negative_templates)
                rating = np.random.choice([1, 2], p=[0.6, 0.4])
            else:
                review_text = np.random.choice(neutral_templates)
                rating = 3
            
            # Add some variation to the text
            variations = [
                "Really ", "Very ", "Quite ", "Extremely ", "Pretty ", ""
            ]
            review_text = np.random.choice(variations) + review_text.lower()
            
            reviews_data.append({
                'review_id': f'R{i+1:06d}',
                'review_text': review_text,
                'rating': rating,
                'category': np.random.choice(categories),
                'helpful_votes': np.random.randint(0, 100),
                'verified_purchase': np.random.choice([True, False], p=[0.8, 0.2])
            })
        
        df = pd.DataFrame(reviews_data)
        
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"Sample dataset saved to: {save_path}")
        
        print(f"Created {len(df)} sample reviews")
        return df


class ResultsSaver:
    """
    Utility class for saving topic modeling results in various formats.
    """
    
    @staticmethod
    def save_topics_to_csv(topics_summary: List[Dict], save_path: str):
        """
        Save topics summary to CSV file.
        
        Args:
            topics_summary: List of topic dictionaries
            save_path: Path to save CSV file
        """
        # Prepare data for CSV
        csv_data = []
        for topic in topics_summary:
            csv_data.append({
                'topic_id': topic['topic_id'],
                'top_words': topic['top_words_string'],
                'all_words': ', '.join(topic['words']),
                'weights': ', '.join([f"{w:.4f}" for w in topic['weights']])
            })
        
        df = pd.DataFrame(csv_data)
        df.to_csv(save_path, index=False)
        print(f"Topics saved to CSV: {save_path}")
    
    @staticmethod
    def save_topics_to_json(topics_summary: List[Dict], save_path: str):
        """
        Save topics summary to JSON file.
        
        Args:
            topics_summary: List of topic dictionaries
            save_path: Path to save JSON file
        """
        with open(save_path, 'w') as f:
            json.dump(topics_summary, f, indent=2)
        print(f"Topics saved to JSON: {save_path}")
    
    @staticmethod
    def save_document_topics(doc_topics: List[List[Tuple]], save_path: str, 
                           doc_ids: List[str] = None):
        """
        Save document-topic distributions to CSV.
        
        Args:
            doc_topics: List of document-topic distributions
            save_path: Path to save CSV file
            doc_ids: List of document IDs (optional)
        """
        # Determine number of topics
        max_topics = 0
        for doc_topic_dist in doc_topics:
            if doc_topic_dist:
                max_topics = max(max_topics, max([topic_id for topic_id, _ in doc_topic_dist]) + 1)
        
        # Create matrix
        doc_topic_matrix = np.zeros((len(doc_topics), max_topics))
        
        for doc_idx, doc_topic_dist in enumerate(doc_topics):
            for topic_id, prob in doc_topic_dist:
                doc_topic_matrix[doc_idx, topic_id] = prob
        
        # Create DataFrame
        columns = [f'topic_{i}_prob' for i in range(max_topics)]
        df = pd.DataFrame(doc_topic_matrix, columns=columns)
        
        if doc_ids:
            df['document_id'] = doc_ids
            df = df[['document_id'] + columns]
        
        df.to_csv(save_path, index=False)
        print(f"Document topics saved to CSV: {save_path}")


class Visualizer:
    """
    Utility class for creating various visualizations for topic modeling results.
    """
    
    @staticmethod
    def plot_coherence_scores(topic_range: List[int], coherence_scores: List[float], 
                            save_path: str = None):
        """
        Plot coherence scores vs number of topics.
        
        Args:
            topic_range: List of topic numbers
            coherence_scores: List of corresponding coherence scores
            save_path: Path to save plot (optional)
        """
        plt.figure(figsize=(10, 6))
        plt.plot(topic_range, coherence_scores, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('Number of Topics', fontsize=12)
        plt.ylabel('Coherence Score', fontsize=12)
        plt.title('Coherence Score vs Number of Topics', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(topic_range)
        
        # Highlight best score
        best_idx = np.argmax(coherence_scores)
        plt.annotate(f'Best: {topic_range[best_idx]} topics\n({coherence_scores[best_idx]:.4f})',
                    xy=(topic_range[best_idx], coherence_scores[best_idx]),
                    xytext=(topic_range[best_idx]+1, coherence_scores[best_idx]+0.01),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                    fontsize=10, fontweight='bold', color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Coherence plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_topic_distribution(doc_topics: List[List[Tuple]], num_topics: int,
                              save_path: str = None):
        """
        Plot distribution of topics across documents.
        
        Args:
            doc_topics: List of document-topic distributions
            num_topics: Total number of topics
            save_path: Path to save plot (optional)
        """
        # Count dominant topics
        dominant_topics = []
        for doc_topic_dist in doc_topics:
            if doc_topic_dist:
                dominant_topic = max(doc_topic_dist, key=lambda x: x[1])[0]
                dominant_topics.append(dominant_topic)
        
        # Create histogram
        plt.figure(figsize=(12, 6))
        topic_counts = np.bincount(dominant_topics, minlength=num_topics)
        
        bars = plt.bar(range(num_topics), topic_counts, alpha=0.7, color='skyblue', edgecolor='navy')
        plt.xlabel('Topic ID', fontsize=12)
        plt.ylabel('Number of Documents', fontsize=12)
        plt.title('Distribution of Dominant Topics Across Documents', fontsize=14, fontweight='bold')
        plt.xticks(range(num_topics))
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{int(height)}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Topic distribution plot saved to: {save_path}")
        
        plt.show()
    
    @staticmethod
    def plot_topic_words_heatmap(topics_summary: List[Dict], save_path: str = None):
        """
        Create heatmap showing word weights across topics.
        
        Args:
            topics_summary: List of topic dictionaries
            save_path: Path to save plot (optional)
        """
        # Get all unique words
        all_words = set()
        for topic in topics_summary:
            all_words.update(topic['words'][:10])  # Top 10 words per topic
        all_words = sorted(list(all_words))
        
        # Create matrix
        matrix = np.zeros((len(topics_summary), len(all_words)))
        
        for topic_idx, topic in enumerate(topics_summary):
            word_weights = dict(zip(topic['words'], topic['weights']))
            for word_idx, word in enumerate(all_words):
                matrix[topic_idx, word_idx] = word_weights.get(word, 0)
        
        # Create heatmap
        plt.figure(figsize=(20, 8))
        sns.heatmap(matrix, 
                   xticklabels=all_words, 
                   yticklabels=[f'Topic {i}' for i in range(len(topics_summary))],
                   cmap='YlOrRd', 
                   annot=False, 
                   cbar_kws={'label': 'Word Weight'})
        
        plt.title('Topic-Word Weight Heatmap', fontsize=16, fontweight='bold')
        plt.xlabel('Words', fontsize=12)
        plt.ylabel('Topics', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap saved to: {save_path}")
        
        plt.show()


class ModelEvaluator:
    """
    Utility class for evaluating topic modeling results.
    """
    
    @staticmethod
    def calculate_topic_diversity(topics_summary: List[Dict], top_n: int = 10) -> float:
        """
        Calculate topic diversity (what proportion of top words are unique across topics).
        
        Args:
            topics_summary: List of topic dictionaries
            top_n: Number of top words to consider per topic
            
        Returns:
            Topic diversity score (0-1, higher is better)
        """
        all_top_words = []
        for topic in topics_summary:
            all_top_words.extend(topic['words'][:top_n])
        
        unique_words = len(set(all_top_words))
        total_words = len(all_top_words)
        
        diversity = unique_words / total_words if total_words > 0 else 0
        return diversity
    
    @staticmethod
    def get_topic_quality_metrics(lda_model, corpus, dictionary, tokenized_docs) -> Dict:
        """
        Calculate various quality metrics for the topic model.
        
        Args:
            lda_model: Trained LDA model
            corpus: Gensim corpus
            dictionary: Gensim dictionary
            tokenized_docs: List of tokenized documents
            
        Returns:
            Dictionary with quality metrics
        """
        from gensim.models import CoherenceModel
        
        metrics = {}
        
        # Coherence score
        coherence_model = CoherenceModel(
            model=lda_model, texts=tokenized_docs, 
            dictionary=dictionary, coherence='c_v'
        )
        metrics['coherence_cv'] = coherence_model.get_coherence()
        
        # Perplexity (lower is better)
        metrics['perplexity'] = np.exp2(-lda_model.log_perplexity(corpus))
        
        # Number of topics
        metrics['num_topics'] = lda_model.num_topics
        
        return metrics
    
    @staticmethod
    def print_evaluation_report(metrics: Dict, topics_summary: List[Dict]):
        """
        Print a comprehensive evaluation report.
        
        Args:
            metrics: Dictionary with quality metrics
            topics_summary: List of topic dictionaries
        """
        print("=" * 80)
        print("TOPIC MODEL EVALUATION REPORT")
        print("=" * 80)
        
        print(f"Number of Topics: {metrics.get('num_topics', 'N/A')}")
        print(f"Coherence Score (C_V): {metrics.get('coherence_cv', 'N/A'):.4f}")
        print(f"Perplexity: {metrics.get('perplexity', 'N/A'):.2f}")
        
        # Topic diversity
        diversity = ModelEvaluator.calculate_topic_diversity(topics_summary)
        print(f"Topic Diversity: {diversity:.4f}")
        
        print("\nInterpretation:")
        print("- Coherence Score: Higher is better (typically 0.3-0.7)")
        print("- Perplexity: Lower is better")
        print("- Topic Diversity: Higher is better (1.0 = no word overlap)")
        
        print("=" * 80)


def create_project_report(topics_summary: List[Dict], metrics: Dict, 
                         save_path: str = None) -> str:
    """
    Create a comprehensive project report.
    
    Args:
        topics_summary: List of topic dictionaries
        metrics: Dictionary with quality metrics
        save_path: Path to save report (optional)
        
    Returns:
        Report content as string
    """
    report = f"""
# Topic Modeling Project Report
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Model Performance Metrics
- **Number of Topics**: {metrics.get('num_topics', 'N/A')}
- **Coherence Score (C_V)**: {metrics.get('coherence_cv', 'N/A'):.4f}
- **Perplexity**: {metrics.get('perplexity', 'N/A'):.2f}
- **Topic Diversity**: {ModelEvaluator.calculate_topic_diversity(topics_summary):.4f}

## Discovered Topics

"""
    
    for topic in topics_summary:
        report += f"""
### Topic {topic['topic_id']}
**Top Words**: {topic['top_words_string']}
**All Words**: {', '.join(topic['words'])}

"""
    
    report += """
## Interpretation Guide
- **Coherence Score**: Measures how well topics are formed (higher = better, typically 0.3-0.7)
- **Perplexity**: Measures model uncertainty (lower = better)
- **Topic Diversity**: Proportion of unique words across topics (higher = better)

## Next Steps
1. Review topics for business relevance
2. Adjust number of topics if needed
3. Apply model to new documents for classification
4. Use insights for product improvement or customer segmentation
"""
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(report)
        print(f"Report saved to: {save_path}")
    
    return report


if __name__ == "__main__":
    # Example usage
    print("Testing Helper Utilities...")
    
    # Create sample dataset
    data_loader = DataLoader()
    sample_df = data_loader.create_sample_dataset(num_reviews=100)
    print(f"Sample dataset shape: {sample_df.shape}")
    print(f"Sample review: {sample_df['review_text'].iloc[0]}")
    
    # Test visualization with dummy data
    visualizer = Visualizer()
    
    # Test coherence plot
    topic_range = list(range(2, 11))
    coherence_scores = np.random.rand(len(topic_range)) * 0.3 + 0.3
    visualizer.plot_coherence_scores(topic_range, coherence_scores)
    
    print("Helper utilities test completed!")