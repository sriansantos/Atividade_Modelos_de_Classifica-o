import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier # Troca para Árvores
from sklearn.pipeline import Pipeline
import pickle
import os
import nltk
from nltk.stem import RSLPStemmer # Stemming para Português

# Baixa os dados necessários para o Stemming (Roda apenas uma vez)
try:
    nltk.data.find('stemmers/rslp')
except LookupError:
    nltk.download('rslp')

class SentimentAnalyzer:
    def __init__(self, model_path="model.pkl"):
        self.model_path = model_path
        self.stemmer = RSLPStemmer()
        self.stop_words = ['o', 'a', 'os', 'as', 'de', 'do', 'da', 'dos', 'das', 'em', 'um', 'uma', 'e', 'que', 'no', 'na']
        
        # Vectorizer com TRIGRAMAS (1 a 3 palavras juntas)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3), 
            stop_words=self.stop_words,
            max_df=0.9, # Ignora palavras que aparecem em mais de 90% das notícias
            min_df=2    # Ignora palavras que aparecem em apenas 1 notícia
        )
        
        # Modelo de FLORESTA mais robusto
        self.model = RandomForestClassifier(
            n_estimators=200, # Dobramos o número de árvores
            max_depth=20,     # Evita que a IA "decore" demais
            random_state=42
        )
        
        self.pipeline = None
        self.is_trained = False
        
        # Léxico simples para o "Cold Start" (quando não há treinos ainda)
        self.pos_words = ['bom', 'ótimo', 'excelente', 'positivo', 'ganha', 'sobe', 'sucesso', 'cresce', 'lucro']
        self.neg_words = ['ruim', 'péssimo', 'negativo', 'perde', 'cai', 'erro', 'prejuízo', 'crise', 'queda']

    def _simple_guess(self, text):
        """Um palpite simples baseado em palavras-chave se o modelo não estiver treinado."""
        text = text.lower()
        score = 0
        for word in self.pos_words:
            if word in text: score += 1
        for word in self.neg_words:
            if word in text: score -= 1
        
        if score > 0: return "Positivo"
        if score < 0: return "Negativo"
        return "Neutro"

    def _preprocess(self, text):
        """Limpeza, Negao e Stemming."""
        text = text.lower()
        
        # Tratamento de Negação Simples
        negacoes = ['não', 'jamais', 'nunca', 'nem']
        words = text.split()
        final_words = []
        skip_next = False
        
        for i, w in enumerate(words):
            if w in negacoes and i + 1 < len(words):
                # Junta o 'não' com a próxima palavra: nao_bom, nao_gosto
                final_words.append(f"nao_{self.stemmer.stem(words[i+1])}")
                skip_next = True
            elif skip_next:
                skip_next = False
                continue
            else:
                final_words.append(self.stemmer.stem(w))
                
        return " ".join(final_words)

    def train(self, texts, labels):
        """Treina o modelo com os textos e labels fornecidos."""
        if len(set(labels)) < 2:
            print("Aviso: Necessário pelo menos 2 classes diferentes para treinar o ML.")
            return False
        
        # Aplica o Stemming em todos os textos de treino
        processed_texts = [self._preprocess(t) for t in texts]
        
        self.pipeline = Pipeline([
            ('tfidf', self.vectorizer),
            ('clf', self.model)
        ])
        
        self.pipeline.fit(processed_texts, labels)
        self.is_trained = True
        
        # Salva o modelo
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.pipeline, f)
        return True

    def load_model(self):
        """Carrega o modelo do disco se existir."""
        if os.path.exists(self.model_path):
            with open(self.model_path, 'rb') as f:
                self.pipeline = pickle.load(f)
            self.is_trained = True
            return True
        return False

    def predict(self, text):
        """Prediz o sentimento e a confiança."""
        if not self.is_trained:
            # Se não tiver modelo treinado, usa o palpite simples
            return self._simple_guess(text), 0.5
        
        # Aplica Stemming antes de predizer
        processed_text = self._preprocess(text)
        
        label = self.pipeline.predict([processed_text])[0]
        # Pega a probabilidade da classe predita
        probs = self.pipeline.predict_proba([processed_text])[0]
        max_prob = max(probs)
        
        return label, max_prob
