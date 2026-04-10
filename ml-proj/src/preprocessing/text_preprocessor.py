"""
Text Preprocessor for Topic Modeling
====================================
This module handles all text preprocessing steps required for topic modeling:
- Text cleaning and normalization
- Stop word removal
- Tokenization and lemmatization
- N-gram creation
"""

import re
import string
import pandas as pd
import numpy as np
from typing import List, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')


class TextPreprocessor:
    """
    A comprehensive text preprocessor for topic modeling on product reviews.
    
    This class handles all aspects of text preprocessing including:
    - Basic text cleaning (lowercasing, removing special characters)
    - Stop word removal (with custom additions for product reviews)
    - Lemmatization with POS tagging
    - Minimum word length filtering
    - Document length filtering
    """
    
    def __init__(self, min_word_length: int = 3, min_doc_length: int = 10):
        """
        Initialize the text preprocessor.
        
        Args:
            min_word_length: Minimum length of words to keep
            min_doc_length: Minimum number of words required in a document
        """
        self.min_word_length = min_word_length
        self.min_doc_length = min_doc_length
        self.lemmatizer = WordNetLemmatizer()
        
        # Standard English stop words
        self.stop_words = set(stopwords.words('english'))
        
        # Add custom stop words common in product reviews
        custom_stops = {
            'product', 'item', 'thing', 'stuff', 'amazon', 'purchase', 'buy', 'bought',
            'order', 'ordered', 'review', 'star', 'stars', 'rating', 'recommend',
            'would', 'could', 'should', 'get', 'got', 'getting', 'go', 'going',
            'use', 'used', 'using', 'one', 'two', 'three', 'also', 'really',
            'much', 'many', 'lot', 'lots', 'pretty', 'quite', 'very', 'well'
        }
        self.stop_words.update(custom_stops)
    
    def get_wordnet_pos(self, word: str) -> str:
        """
        Map POS tag to first character used by WordNetLemmatizer.
        
        Args:
            word: Input word
            
        Returns:
            WordNet POS tag
        """
        tag = nltk.pos_tag([word])[0][1][0].upper()
        tag_dict = {
            "J": wordnet.ADJ,
            "N": wordnet.NOUN,
            "V": wordnet.VERB,
            "R": wordnet.ADV
        }
        return tag_dict.get(tag, wordnet.NOUN)
    
    def clean_text(self, text: str) -> str:
        """
        Perform basic text cleaning.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_lemmatize(self, text: str) -> List[str]:
        """
        Tokenize text and apply lemmatization with POS tagging.
        
        Args:
            text: Input text string
            
        Returns:
            List of lemmatized tokens
        """
        if not text:
            return []
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stop words and short words, then lemmatize
        processed_tokens = []
        for token in tokens:
            if (token not in self.stop_words and 
                len(token) >= self.min_word_length and
                token.isalpha()):
                
                # Get POS tag and lemmatize
                pos_tag = self.get_wordnet_pos(token)
                lemmatized = self.lemmatizer.lemmatize(token, pos_tag)
                processed_tokens.append(lemmatized)
        
        return processed_tokens
    
    def preprocess_documents(self, documents: List[str]) -> Tuple[List[str], List[List[str]]]:
        """
        Preprocess a list of documents for topic modeling.
        
        Args:
            documents: List of raw text documents
            
        Returns:
            Tuple of (processed_texts, tokenized_docs)
            - processed_texts: List of preprocessed text strings
            - tokenized_docs: List of tokenized documents for LDA
        """
        processed_texts = []
        tokenized_docs = []
        
        print(f"Preprocessing {len(documents)} documents...")
        
        for i, doc in enumerate(documents):
            if i % 1000 == 0:
                print(f"Processed {i} documents...")
            
            # Clean text
            cleaned = self.clean_text(doc)
            
            # Tokenize and lemmatize
            tokens = self.tokenize_and_lemmatize(cleaned)
            
            # Filter documents that are too short
            if len(tokens) >= self.min_doc_length:
                processed_texts.append(' '.join(tokens))
                tokenized_docs.append(tokens)
        
        print(f"Preprocessing complete. {len(processed_texts)} documents retained out of {len(documents)}")
        return processed_texts, tokenized_docs
    
    def create_bow_corpus(self, tokenized_docs: List[List[str]], min_count: int = 5):
        """
        Create bag-of-words corpus for LDA.
        
        Args:
            tokenized_docs: List of tokenized documents
            min_count: Minimum word frequency to include in vocabulary
            
        Returns:
            Tuple of (corpus, dictionary)
        """
        from gensim import corpora
        
        # Create dictionary
        dictionary = corpora.Dictionary(tokenized_docs)
        
        # Filter extremes
        dictionary.filter_extremes(
            no_below=min_count,  # Remove words that appear in less than min_count documents
            no_above=0.8,        # Remove words that appear in more than 80% of documents
            keep_n=10000         # Keep only the most frequent 10,000 words
        )
        
        # Create corpus
        corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]
        
        print(f"Dictionary created with {len(dictionary)} unique tokens")
        print(f"Corpus created with {len(corpus)} documents")
        
        return corpus, dictionary
    
    def create_tfidf_matrix(self, processed_texts: List[str], max_features: int = 5000):
        """
        Create TF-IDF matrix for alternative topic modeling approaches.
        
        Args:
            processed_texts: List of preprocessed text strings
            max_features: Maximum number of features to extract
            
        Returns:
            Tuple of (tfidf_matrix, feature_names, vectorizer)
        """
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),  # Include both unigrams and bigrams
            max_df=0.8,          # Ignore terms that appear in > 80% of documents
            min_df=5             # Ignore terms that appear in < 5 documents
        )
        
        tfidf_matrix = vectorizer.fit_transform(processed_texts)
        feature_names = vectorizer.get_feature_names_out()
        
        print(f"TF-IDF matrix created: {tfidf_matrix.shape}")
        
        return tfidf_matrix, feature_names, vectorizer


def load_and_preprocess_reviews(file_path: str, text_column: str = 'review_text', 
                               sample_size: int = None) -> Tuple[List[str], List[List[str]]]:
    """
    Load product reviews from CSV and preprocess them.
    
    Args:
        file_path: Path to CSV file containing reviews
        text_column: Name of the column containing review text
        sample_size: Number of reviews to sample (None for all)
        
    Returns:
        Tuple of (processed_texts, tokenized_docs)
    """
    print(f"Loading reviews from {file_path}...")
    
    # Load data
    df = pd.read_csv(file_path)
    print(f"Loaded {len(df)} reviews")
    
    # Sample data if requested
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
        print(f"Sampled {len(df)} reviews")
    
    # Extract text column
    reviews = df[text_column].dropna().tolist()
    print(f"Processing {len(reviews)} reviews after removing null values")
    
    # Preprocess
    preprocessor = TextPreprocessor()
    processed_texts, tokenized_docs = preprocessor.preprocess_documents(reviews)
    
    return processed_texts, tokenized_docs


if __name__ == "__main__":
    # Example usage
    sample_reviews = [
        "This product is amazing! Great quality and fast delivery. Highly recommend!",
        "Poor quality item. Arrived damaged and took forever to ship. Would not buy again.",
        "Good value for money. Works as expected. Delivery was quick.",
        "Excellent customer service. The product works perfectly and looks great."
    ]
    
    preprocessor = TextPreprocessor()
    processed_texts, tokenized_docs = preprocessor.preprocess_documents(sample_reviews)
    
    print("\nOriginal reviews:")
    for i, review in enumerate(sample_reviews):
        print(f"{i+1}. {review}")
    
    print("\nProcessed reviews:")
    for i, review in enumerate(processed_texts):
        print(f"{i+1}. {review}")
    
    print("\nTokenized reviews:")
    for i, tokens in enumerate(tokenized_docs):
        print(f"{i+1}. {tokens}")