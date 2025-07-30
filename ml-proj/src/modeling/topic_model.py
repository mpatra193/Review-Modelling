"""
Topic Modeling Module
====================
This module implements LDA (Latent Dirichlet Allocation) topic modeling for product reviews.
Includes model training, evaluation, and topic extraction functionality.
"""

import os
import pickle
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from gensim import models, corpora
from gensim.models import CoherenceModel
import pyLDAvis.gensim_models as gensimvis
import pyLDAvis
from sklearn.decomposition import LatentDirichletAllocation as SklearnLDA
from sklearn.feature_extraction.text import CountVectorizer
import warnings
warnings.filterwarnings('ignore')


class TopicModeler:
    """
    A comprehensive topic modeling class using LDA (Latent Dirichlet Allocation).
    
    This class provides functionality for:
    - Training LDA models with different numbers of topics
    - Evaluating model performance using coherence scores
    - Extracting and interpreting topics
    - Visualizing results
    - Saving and loading trained models
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the TopicModeler.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.lda_model = None
        self.dictionary = None
        self.corpus = None
        self.tokenized_docs = None
        self.num_topics = None
        
    def train_lda_model(self, corpus, dictionary, tokenized_docs: List[List[str]], 
                       num_topics: int = 5, alpha: str = 'auto', beta: str = 'auto',
                       iterations: int = 1000, passes: int = 20) -> models.LdaModel:
        """
        Train an LDA model using Gensim.
        
        Args:
            corpus: Gensim corpus (bag-of-words representation)
            dictionary: Gensim dictionary
            tokenized_docs: List of tokenized documents
            num_topics: Number of topics to discover
            alpha: Document-topic density (higher = more topics per document)
            beta: Topic-word density (higher = more words per topic)
            iterations: Number of iterations during training
            passes: Number of passes through the corpus during training
            
        Returns:
            Trained LDA model
        """
        print(f"Training LDA model with {num_topics} topics...")
        
        self.corpus = corpus
        self.dictionary = dictionary
        self.tokenized_docs = tokenized_docs
        self.num_topics = num_topics
        
        # Train LDA model
        self.lda_model = models.LdaModel(
            corpus=corpus,
            id2word=dictionary,
            num_topics=num_topics,
            random_state=self.random_state,
            alpha=alpha,
            eta=beta,
            iterations=iterations,
            passes=passes,
            per_word_topics=True,
            eval_every=10
        )
        
        print("LDA model training completed!")
        return self.lda_model
    
    def calculate_coherence_score(self, model=None, tokenized_docs=None) -> float:
        """
        Calculate coherence score for the LDA model.
        
        Args:
            model: LDA model (uses self.lda_model if None)
            tokenized_docs: Tokenized documents (uses self.tokenized_docs if None)
            
        Returns:
            Coherence score (higher is better)
        """
        if model is None:
            model = self.lda_model
        if tokenized_docs is None:
            tokenized_docs = self.tokenized_docs
            
        if model is None or tokenized_docs is None:
            raise ValueError("Model and tokenized_docs must be provided or already set")
        
        coherence_model = CoherenceModel(
            model=model,
            texts=tokenized_docs,
            dictionary=self.dictionary,
            coherence='c_v'
        )
        
        coherence_score = coherence_model.get_coherence()
        print(f"Coherence Score: {coherence_score:.4f}")
        
        return coherence_score
    
    def find_optimal_topics(self, corpus, dictionary, tokenized_docs: List[List[str]],
                           min_topics: int = 2, max_topics: int = 15, step: int = 1) -> Dict:
        """
        Find optimal number of topics by testing different values and measuring coherence.
        
        Args:
            corpus: Gensim corpus
            dictionary: Gensim dictionary  
            tokenized_docs: List of tokenized documents
            min_topics: Minimum number of topics to test
            max_topics: Maximum number of topics to test
            step: Step size for topic range
            
        Returns:
            Dictionary with topic numbers, models, and coherence scores
        """
        print(f"Finding optimal number of topics ({min_topics}-{max_topics})...")
        
        topic_range = range(min_topics, max_topics + 1, step)
        coherence_scores = []
        models_list = []
        
        for num_topics in topic_range:
            print(f"Testing {num_topics} topics...")
            
            # Train model
            lda_model = models.LdaModel(
                corpus=corpus,
                id2word=dictionary,
                num_topics=num_topics,
                random_state=self.random_state,
                alpha='auto',
                eta='auto',
                iterations=1000,
                passes=10,
                per_word_topics=True
            )
            
            models_list.append(lda_model)
            
            # Calculate coherence
            coherence_model = CoherenceModel(
                model=lda_model,
                texts=tokenized_docs,
                dictionary=dictionary,
                coherence='c_v'
            )
            coherence_score = coherence_model.get_coherence()
            coherence_scores.append(coherence_score)
            
            print(f"Topics: {num_topics}, Coherence: {coherence_score:.4f}")
        
        # Find optimal number of topics
        optimal_idx = np.argmax(coherence_scores)
        optimal_topics = list(topic_range)[optimal_idx]
        optimal_score = coherence_scores[optimal_idx]
        
        print(f"\nOptimal number of topics: {optimal_topics} (Coherence: {optimal_score:.4f})")
        
        # Set the best model
        self.lda_model = models_list[optimal_idx]
        self.num_topics = optimal_topics
        self.corpus = corpus
        self.dictionary = dictionary
        self.tokenized_docs = tokenized_docs
        
        return {
            'topic_range': list(topic_range),
            'coherence_scores': coherence_scores,
            'models': models_list,
            'optimal_topics': optimal_topics,
            'optimal_score': optimal_score,
            'optimal_model': self.lda_model
        }
    
    def get_topics_summary(self, num_words: int = 10) -> List[Dict]:
        """
        Get a summary of all topics with their top words and weights.
        
        Args:
            num_words: Number of top words to include for each topic
            
        Returns:
            List of dictionaries containing topic information
        """
        if self.lda_model is None:
            raise ValueError("Model must be trained first")
        
        topics_summary = []
        
        for topic_id in range(self.num_topics):
            # Get topic words and weights
            topic_words = self.lda_model.show_topic(topic_id, topn=num_words)
            
            # Extract words and weights
            words = [word for word, weight in topic_words]
            weights = [weight for word, weight in topic_words]
            
            topic_info = {
                'topic_id': topic_id,
                'words': words,
                'weights': weights,
                'top_words_string': ', '.join(words[:5])  # Top 5 words as string
            }
            
            topics_summary.append(topic_info)
        
        return topics_summary
    
    def get_document_topics(self, min_probability: float = 0.1) -> List[List[Tuple]]:
        """
        Get topic distribution for each document.
        
        Args:
            min_probability: Minimum probability threshold for topic assignment
            
        Returns:
            List of topic distributions for each document
        """
        if self.lda_model is None or self.corpus is None:
            raise ValueError("Model and corpus must be available")
        
        doc_topics = []
        
        for doc_bow in self.corpus:
            doc_topic_dist = self.lda_model.get_document_topics(
                doc_bow, 
                minimum_probability=min_probability
            )
            doc_topics.append(doc_topic_dist)
        
        return doc_topics
    
    def create_topic_visualization(self, save_path: str = None) -> str:
        """
        Create interactive topic visualization using pyLDAvis.
        
        Args:
            save_path: Path to save HTML file (optional)
            
        Returns:
            HTML content or file path
        """
        if self.lda_model is None:
            raise ValueError("Model must be trained first")
        
        print("Creating interactive topic visualization...")
        
        # Prepare visualization
        vis_data = gensimvis.prepare(
            self.lda_model, 
            self.corpus, 
            self.dictionary,
            sort_topics=False
        )
        
        if save_path:
            # Save as HTML file
            pyLDAvis.save_html(vis_data, save_path)
            print(f"Visualization saved to: {save_path}")
            return save_path
        else:
            # Return HTML content
            return pyLDAvis.prepared_data_to_html(vis_data)
    
    def create_topic_wordclouds(self, save_dir: str = None, figsize: Tuple = (15, 10)):
        """
        Create word clouds for each topic.
        
        Args:
            save_dir: Directory to save word cloud images
            figsize: Figure size for the plot
        """
        if self.lda_model is None:
            raise ValueError("Model must be trained first")
        
        print("Creating topic word clouds...")
        
        # Set up the plot
        cols = 3
        rows = (self.num_topics + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        axes = axes.flatten() if self.num_topics > 1 else [axes]
        
        for topic_id in range(self.num_topics):
            # Get topic words and weights
            topic_words = dict(self.lda_model.show_topic(topic_id, topn=20))
            
            # Create word cloud
            wordcloud = WordCloud(
                width=400, 
                height=300, 
                background_color='white',
                colormap='viridis',
                max_words=20
            ).generate_from_frequencies(topic_words)
            
            # Plot
            ax = axes[topic_id]
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.set_title(f'Topic {topic_id}', fontsize=14, fontweight='bold')
            ax.axis('off')
        
        # Hide unused subplots
        for i in range(self.num_topics, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        if save_dir:
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            save_path = os.path.join(save_dir, 'topic_wordclouds.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Word clouds saved to: {save_path}")
        
        plt.show()
    
    def analyze_topic_trends(self, doc_topics: List[List[Tuple]], 
                           timestamps: List = None) -> pd.DataFrame:
        """
        Analyze topic trends over time (if timestamps are available).
        
        Args:
            doc_topics: Document-topic distributions
            timestamps: List of timestamps for each document
            
        Returns:
            DataFrame with topic trends
        """
        # Create topic matrix
        topic_matrix = np.zeros((len(doc_topics), self.num_topics))
        
        for doc_idx, doc_topic_dist in enumerate(doc_topics):
            for topic_id, prob in doc_topic_dist:
                topic_matrix[doc_idx, topic_id] = prob
        
        # Create DataFrame
        topic_df = pd.DataFrame(
            topic_matrix, 
            columns=[f'Topic_{i}' for i in range(self.num_topics)]
        )
        
        if timestamps:
            topic_df['timestamp'] = timestamps
            
        return topic_df
    
    def save_model(self, save_dir: str, model_name: str = 'lda_model'):
        """
        Save the trained model and associated data.
        
        Args:
            save_dir: Directory to save model files
            model_name: Base name for model files
        """
        if self.lda_model is None:
            raise ValueError("No model to save")
        
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save LDA model
        model_path = os.path.join(save_dir, f'{model_name}.model')
        self.lda_model.save(model_path)
        
        # Save dictionary
        dict_path = os.path.join(save_dir, f'{model_name}_dictionary.dict')
        self.dictionary.save(dict_path)
        
        # Save corpus
        corpus_path = os.path.join(save_dir, f'{model_name}_corpus.pkl')
        with open(corpus_path, 'wb') as f:
            pickle.dump(self.corpus, f)
        
        # Save metadata
        metadata = {
            'num_topics': self.num_topics,
            'random_state': self.random_state,
            'model_path': model_path,
            'dict_path': dict_path,
            'corpus_path': corpus_path
        }
        
        metadata_path = os.path.join(save_dir, f'{model_name}_metadata.pkl')
        with open(metadata_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Model saved to: {save_dir}")
        print(f"Files created: {model_name}.model, {model_name}_dictionary.dict, {model_name}_corpus.pkl, {model_name}_metadata.pkl")
    
    def load_model(self, save_dir: str, model_name: str = 'lda_model'):
        """
        Load a previously saved model.
        
        Args:
            save_dir: Directory containing model files
            model_name: Base name of model files
        """
        # Load metadata
        metadata_path = os.path.join(save_dir, f'{model_name}_metadata.pkl')
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        
        # Load LDA model
        model_path = os.path.join(save_dir, f'{model_name}.model')
        self.lda_model = models.LdaModel.load(model_path)
        
        # Load dictionary
        dict_path = os.path.join(save_dir, f'{model_name}_dictionary.dict')
        self.dictionary = corpora.Dictionary.load(dict_path)
        
        # Load corpus
        corpus_path = os.path.join(save_dir, f'{model_name}_corpus.pkl')
        with open(corpus_path, 'rb') as f:
            self.corpus = pickle.load(f)
        
        # Set attributes
        self.num_topics = metadata['num_topics']
        self.random_state = metadata['random_state']
        
        print(f"Model loaded from: {save_dir}")
    
    def print_topics_summary(self, num_words: int = 10):
        """
        Print a formatted summary of all topics.
        
        Args:
            num_words: Number of top words to display for each topic
        """
        if self.lda_model is None:
            raise ValueError("Model must be trained first")
        
        topics_summary = self.get_topics_summary(num_words)
        
        print("=" * 80)
        print(f"TOPIC MODELING RESULTS - {self.num_topics} Topics")
        print("=" * 80)
        
        for topic_info in topics_summary:
            topic_id = topic_info['topic_id']
            words = topic_info['words']
            weights = topic_info['weights']
            
            print(f"\nTopic {topic_id}:")
            print("-" * 20)
            
            for i, (word, weight) in enumerate(zip(words, weights)):
                print(f"  {i+1:2d}. {word:<15} ({weight:.4f})")
        
        print("\n" + "=" * 80)


class SklearnTopicModeler:
    """
    Alternative topic modeling implementation using scikit-learn's LDA.
    Useful for comparison and when working with TF-IDF matrices.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the scikit-learn based topic modeler.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.lda_model = None
        self.vectorizer = None
        self.feature_names = None
        self.num_topics = None
    
    def train_sklearn_lda(self, documents: List[str], num_topics: int = 5, 
                         max_features: int = 5000, max_iter: int = 20):
        """
        Train LDA model using scikit-learn.
        
        Args:
            documents: List of preprocessed text documents
            num_topics: Number of topics to discover
            max_features: Maximum number of features for vectorization
            max_iter: Maximum number of iterations
            
        Returns:
            Trained LDA model
        """
        print(f"Training scikit-learn LDA with {num_topics} topics...")
        
        # Create count vectorizer (LDA works better with raw token counts)
        self.vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            max_df=0.8,
            min_df=5,
            stop_words='english'
        )
        
        # Transform documents to document-term matrix
        doc_term_matrix = self.vectorizer.fit_transform(documents)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        # Train LDA model
        self.lda_model = SklearnLDA(
            n_components=num_topics,
            random_state=self.random_state,
            max_iter=max_iter,
            learning_method='batch'
        )
        
        self.lda_model.fit(doc_term_matrix)
        self.num_topics = num_topics
        
        print("Scikit-learn LDA training completed!")
        return self.lda_model
    
    def get_topic_words(self, num_words: int = 10) -> List[List[str]]:
        """
        Get top words for each topic.
        
        Args:
            num_words: Number of top words per topic
            
        Returns:
            List of lists containing top words for each topic
        """
        if self.lda_model is None:
            raise ValueError("Model must be trained first")
        
        topics = []
        for topic_idx, topic in enumerate(self.lda_model.components_):
            top_words_idx = topic.argsort()[-num_words:][::-1]
            top_words = [self.feature_names[i] for i in top_words_idx]
            topics.append(top_words)
        
        return topics


def compare_models(gensim_model: TopicModeler, sklearn_model: SklearnTopicModeler, 
                  num_words: int = 10):
    """
    Compare topics from Gensim and scikit-learn LDA models.
    
    Args:
        gensim_model: Trained Gensim TopicModeler
        sklearn_model: Trained scikit-learn TopicModeler
        num_words: Number of words to compare per topic
    """
    print("=" * 80)
    print("MODEL COMPARISON - Gensim vs Scikit-learn LDA")
    print("=" * 80)
    
    # Get topics from both models
    gensim_topics = gensim_model.get_topics_summary(num_words)
    sklearn_topics = sklearn_model.get_topic_words(num_words)
    
    max_topics = min(len(gensim_topics), len(sklearn_topics))
    
    for i in range(max_topics):
        print(f"\n--- Topic {i} ---")
        print(f"Gensim:     {', '.join(gensim_topics[i]['words'][:5])}")
        print(f"Sklearn:    {', '.join(sklearn_topics[i][:5])}")


if __name__ == "__main__":
    # Example usage with sample data
    print("Topic Modeling Example")
    print("=" * 50)
    
    # Sample product reviews
    sample_reviews = [
        "great product excellent quality fast delivery recommend",
        "poor quality item damaged slow shipping disappointed", 
        "good value money works expected quick delivery",
        "excellent customer service product works perfectly looks great",
        "battery life amazing charge lasts long time",
        "screen quality excellent bright clear colors",
        "price expensive product quality justify cost",
        "packaging damaged arrived broken pieces missing",
        "easy install setup instructions clear simple",
        "customer support helpful quick response problem solved"
    ]
    
    # Create sample corpus for demonstration
    from gensim import corpora
    
    # Tokenize (simple tokenization for demo)
    tokenized_docs = [doc.split() for doc in sample_reviews]
    
    # Create dictionary and corpus
    dictionary = corpora.Dictionary(tokenized_docs)
    corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
    
    # Initialize and train model
    topic_modeler = TopicModeler()
    lda_model = topic_modeler.train_lda_model(
        corpus=corpus,
        dictionary=dictionary,
        tokenized_docs=tokenized_docs,
        num_topics=3,
        passes=10,
        iterations=100
    )
    
    # Print topics
    topic_modeler.print_topics_summary(num_words=5)
    
    # Calculate coherence
    coherence_score = topic_modeler.calculate_coherence_score()
    print(f"\nCoherence Score: {coherence_score:.4f}")
    
    print("\nExample completed successfully!")