# ============================================================
# model.py - Análise de Sentimentos com IA
# Estilo simples e direto (inspirado no exemplo TFLearn/Titanic)
# Adaptado para notícias ambientais do MongoDB
# ============================================================

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import time
import matplotlib.pyplot as plt
import nltk
from nltk.stem import RSLPStemmer

# Baixa dados do NLTK (roda apenas 1 vez)
try:
    nltk.data.find('stemmers/rslp')
except LookupError:
    nltk.download('rslp')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


# ============================================
# VARIÁVEIS GLOBAIS (estado do modelo)
# ============================================
stemmer = RSLPStemmer()
# Usa a lista COMPLETA de stopwords do NLTK para Português (~200 palavras)
# Igual ao exemplo do Chatbot: nltk.corpus.stopwords.words('portuguese')
stop_words = nltk.corpus.stopwords.words('portuguese')

modelo = None               # O modelo treinado (equivalente ao model = tflearn.DNN(net))
vectorizer_fit = None        # O vectorizer já treinado (para usar no predict)
treinado = False             # Flag se o modelo foi treinado
nome_algoritmo = "MLP"       # Algoritmo atual

# Léxico para Cold Start (quando a IA ainda não foi treinada)
palavras_positivas = [
    'bom', 'ótimo', 'excelente', 'positivo', 'sucesso', 'cresce', 'avanço',
    'preservação', 'preservar', 'conservação', 'conservar', 'proteger', 'proteção',
    'reflorestamento', 'reflorestar', 'recuperação', 'recuperar', 'recuperado',
    'sustentável', 'sustentabilidade', 'renovável', 'reciclagem', 'reciclar',
    'resgatar', 'resgatado', 'salvar', 'salvo', 'salva',
    'redução', 'diminuiu', 'energia solar', 'energia eólica', 'energia limpa',
    'reserva ecológica', 'unidade de conservação', 'área protegida',
    'biodiversidade', 'replantio', 'plantio', 'nascente',
    'acordo climático', 'melhora', 'esperança', 'progresso',
    'despoluir', 'despoluição', 'revitalização','queda', 'queda histórica', 'diminuição', 'diminuição histórica', 'queda de',
]

palavras_negativas = [
    'ruim', 'péssimo', 'negativo', 'crise', 'queda', 'prejuízo', 'pior',
    'desmatamento', 'desmatar', 'desmatado', 'devastação', 'devastar',
    'queimada', 'queimadas', 'incêndio', 'incêndios', 'fogo',
    'poluição', 'poluir', 'contaminação', 'contaminar', 'contaminado',
    'desastre', 'tragédia', 'trágico', 'catastrófico', 'destruição', 'destruir',
    'envenenado', 'envenenamento', 'agrotóxico', 'agrotóxicos', 'cancerígeno',
    'extinção', 'extinto', 'ameaçado', 'ameaça',
    'seca', 'estiagem', 'enchente', 'inundação', 'alagamento',
    'derramamento', 'vazamento', 'rompimento', 'barragem',
    'ilegal', 'crime ambiental', 'multa', 'embargo',
    'mineração ilegal', 'garimpo ilegal', 'pesca ilegal',
    'mortes', 'morte', 'sofrem', 'sofrimento', 'vítimas',
    'desmonte', 'retrocesso', 'colapso', 'risco',
    'lixo', 'esgoto', 'resíduos tóxicos','crescimento', 'crescimento histórico', 'aumento', 'aumento histórico',
]


# ============================================
# Etapa 1: Pré-processamento dos dados
# (equivalente ao preprocess() do exemplo Titanic)
# ============================================
def preprocessar(texto):
    """Limpa o texto: lowercase, trata negação, aplica stemming."""
    texto = texto.lower()

    negacoes = ['não', 'jamais', 'nunca', 'nem']
    palavras = texto.split()
    resultado = []
    pular = False

    for i, p in enumerate(palavras):
        if pular:
            pular = False
            continue
        if p in negacoes and i + 1 < len(palavras):
            resultado.append(f"nao_{stemmer.stem(palavras[i+1])}")
            pular = True
        else:
            resultado.append(stemmer.stem(p))

    return " ".join(resultado)


# ============================================
# Etapa 2: Treinar o modelo
# (equivalente ao model.fit() do exemplo Titanic)
#
# Busca os dados DIRETO do MongoDB, sem receber labels de fora.
# Todo o processo é visível aqui: busca, preprocessa, vetoriza, fit.
# ============================================
def treinar(db, algoritmo="MLP"):
    """Treina o modelo buscando dados diretamente do MongoDB."""
    global modelo, vectorizer_fit, treinado, nome_algoritmo

    # --- Passo 2.1: Buscar dados do MongoDB ---
    print("Buscando notícias classificadas no MongoDB...")
    cursor = db.collection.find({"sentiment": {"$exists": True}})

    textos = []
    sentimentos = []
    for doc in cursor:
        texto = doc.get('corpo') or doc.get('content') or doc.get('text') or doc.get('titulo')
        if texto and doc['sentiment'] != "Neutro":
            textos.append(texto)
            sentimentos.append(doc['sentiment'])

    print(f"Encontradas {len(textos)} notícias (Positivo/Negativo) no banco.")

    if len(set(sentimentos)) < 2:
        print("Aviso: Necessário pelo menos 2 classes (Positivo e Negativo) para treinar.")
        return False

    # --- Passo 2.2: Pré-processar (stemming + negação) ---
    print("Aplicando stemming e tratamento de negação...")
    textos_processados = []
    for t in textos:
        textos_processados.append(preprocessar(t))

    # --- Passo 2.3: Vetorizar com TF-IDF (transforma texto em números) ---
    print("Transformando textos em vetores numéricos (TF-IDF)...")
    vectorizer_fit = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words=stop_words,
        max_df=0.9,
        min_df=1,           # Mantém termos raros (importantes para notícias ambientais)
        max_features=5000   # Mais vocabulário = mais contexto = mais acurácia
    )
    X = vectorizer_fit.fit_transform(textos_processados)
    print(f"Resultado do TF-IDF: matriz {X.shape[0]} textos x {X.shape[1]} features")

    # --- Passo 2.4: Criar o modelo escolhido ---
    nome_algoritmo = algoritmo

    if algoritmo == "MLP":
        # Rede Neural com 3 camadas (128 -> 64 -> 32 neurônios)
        # early_stopping so funciona quando ha dados suficientes para o split de validacao
        # (precisa de pelo menos ~40 amostras por classe para validation_fraction=0.15 funcionar)
        amostras_por_classe = min([sentimentos.count(c) for c in set(sentimentos)])
        usar_early_stopping = amostras_por_classe >= 40

        if usar_early_stopping:
            print("Criando MLPClassifier(hidden_layer_sizes=(128, 64, 32), early_stopping=True)...")
            modelo = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=1000,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42
            )
        else:
            print(f"Dataset pequeno ({amostras_por_classe} amostras na menor classe).")
            print("Criando MLPClassifier(hidden_layer_sizes=(128, 64, 32), early_stopping=False)...")
            modelo = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                max_iter=500,
                early_stopping=False,
                random_state=42
            )
    elif algoritmo == "RandomForest":
        print("Criando RandomForestClassifier(n_estimators=200, max_depth=20)...")
        modelo = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42)
    else:
        print("Criando LogisticRegression(max_iter=1000, class_weight='balanced')...")
        modelo = LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced')

    # --- Passo 2.5: Treinar (FIT) ---
    print(f"Executando modelo.fit(X, sentimentos) com {len(textos)} amostras...")
    modelo.fit(X, sentimentos)
    treinado = True

    print(f"\n[OK] Modelo {algoritmo} treinado com sucesso!")
    return True


# ============================================
# Etapa 3: Predição
# (equivalente ao model.predict() do exemplo Titanic)
# ============================================
def prever(texto):
    """Prediz o sentimento de um texto. Retorna (label, confiança)."""

    if not treinado:
        # Se não tem modelo treinado, usa palavras-chave
        return _palpite_simples(texto), 0.5

    # Passo 3.1: Pré-processa o texto
    texto_processado = preprocessar(texto)

    # Passo 3.2: Transforma em vetor numérico usando o MESMO vectorizer do treino
    X = vectorizer_fit.transform([texto_processado])

    # Passo 3.3: Pede a previsão ao modelo
    label = modelo.predict(X)[0]

    # Passo 3.4: Pega a probabilidade de cada classe
    probs = modelo.predict_proba(X)[0]
    confianca = max(probs)

    return label, confianca


def _palpite_simples(texto):
    """Cold Start: usa palavras-chave quando não tem modelo treinado."""
    texto = texto.lower()
    pos = sum(1 for p in palavras_positivas if p in texto)
    neg = sum(1 for p in palavras_negativas if p in texto)

    if pos > neg:
        return "Positivo"
    return "Negativo"


# ============================================
# Etapa 4: Validação / Benchmark
# (equivalente ao model.evaluate() do exemplo Titanic)
#
# Busca os dados DIRETO do MongoDB, sem receber labels de fora.
# Testa 10 algoritmos diferentes e plota 3 gráficos.
# ============================================
def comparar_modelos(db):
    """Compara vários algoritmos buscando dados direto do MongoDB."""

    # --- Passo 4.1: Buscar dados do MongoDB ---
    print("Buscando notícias classificadas no MongoDB...")
    cursor = db.collection.find({"sentiment": {"$exists": True}})

    textos = []
    sentimentos = []
    for doc in cursor:
        texto = doc.get('corpo') or doc.get('content') or doc.get('text') or doc.get('titulo')
        if texto and doc['sentiment'] != "Neutro":
            textos.append(texto)
            sentimentos.append(doc['sentiment'])

    print(f"Encontradas {len(textos)} notícias para o benchmark.")

    if len(set(sentimentos)) < 2:
        return None, "Aviso: Necessário pelo menos 2 classes (Positivo e Negativo) para testar."

    # --- Passo 4.2: Pré-processar todos os textos ---
    print("Aplicando stemming e tratamento de negação...")
    textos_processados = []
    for t in textos:
        textos_processados.append(preprocessar(t))

    # --- Passo 4.3: Dividir em treino (70%) e teste (30%) ---
    print("Dividindo dados: 70% treino / 30% teste...")
    X_train, X_test, y_train, y_test = train_test_split(
        textos_processados, sentimentos, test_size=0.30, random_state=42
    )
    print(f"Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    # --- Passo 4.4: Vetorizar com TF-IDF ---
    print("Vetorizando com TF-IDF...")
    vec = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words=stop_words,
        max_df=0.9,
        min_df=1,
        max_features=5000
    )
    X_train_tfidf = vec.fit_transform(X_train)
    X_test_tfidf = vec.transform(X_test)
    print(f"Resultado: matriz {X_train_tfidf.shape[0]} x {X_train_tfidf.shape[1]}")

    # Versão densa (necessário para GaussianNB, LDA, QDA)
    print("Convertendo para formato denso (para GaussianNB, LDA, QDA)...")
    X_train_denso = X_train_tfidf.toarray()
    X_test_denso = X_test_tfidf.toarray()

    # --- Passo 4.5: Criar os 10 algoritmos ---
    algos = {
        'GaussianNB': GaussianNB(),
        # early_stopping so é ativado se houver dados suficientes (verificado no try/except)
        'MLP (Rede Neural)': MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, early_stopping=False, random_state=42),
        'DecisionTree': DecisionTreeClassifier(random_state=42),
        'KNN': KNeighborsClassifier(),
        'Regressão Logística': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'LDA': LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto'),
        'SVM': SVC(random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'AdaBoost': AdaBoostClassifier(random_state=42),
        'QDA': Pipeline([('pca', PCA(n_components=50)), ('qda', QuadraticDiscriminantAnalysis(reg_param=0.3))]),
    }

    # Algoritmos que precisam de matriz densa (não aceitam esparsa)
    precisa_denso = ['GaussianNB', 'LDA', 'QDA']

    nomes = list(algos.keys())
    acuracias = []
    tempos_treino = []
    tempos_previsao = []

    # --- Passo 4.6: Treinar e medir cada algoritmo ---
    print("\n--- Treinando cada modelo ---")
    for nome, algo in algos.items():
        # Escolhe dados esparsos ou densos conforme o algoritmo
        if nome in precisa_denso:
            x_tr = X_train_denso
            x_te = X_test_denso
        else:
            x_tr = X_train_tfidf
            x_te = X_test_tfidf

        try:
            # Mede o tempo de treino (fit)
            t0 = time.time()
            algo.fit(x_tr, y_train)         # <-- AQUI acontece o treinamento
            tt = time.time() - t0

            # Mede o tempo de previsão (predict)
            t0 = time.time()
            algo.predict(x_te)              # <-- AQUI acontece a previsão
            tp = time.time() - t0

            # Calcula a acurácia (score)
            acc = algo.score(x_te, y_test)  # <-- AQUI calcula % de acertos

            tempos_treino.append(tt)
            tempos_previsao.append(tp)
            acuracias.append(acc)

            print(f"  -> {nome}: Acurácia={acc:.2%} | Treino={tt:.4f}s | Previsão={tp:.4f}s")

        except Exception as e:
            print(f"  -> {nome} FALHOU: {e}")
            tempos_treino.append(0)
            tempos_previsao.append(0)
            acuracias.append(0)

    # --- Passo 4.7: Gráficos com Matplotlib ---
    print("\nAbrindo gráficos (feche as janelas para continuar)...")

    # Gráfico 1: Acurácia
    fig1 = plt.figure(figsize=(10, 6))
    ax1 = fig1.add_axes([0.1, 0.2, 0.8, 0.7])
    ax1.bar(nomes, acuracias, color='skyblue')
    ax1.set_title('Comparação - Acurácia')
    ax1.set_ylabel('Acurácia')
    plt.xticks(rotation=45, ha='right')

    # Gráfico 2: Tempo de Treinamento
    fig2 = plt.figure(figsize=(10, 6))
    ax2 = fig2.add_axes([0.1, 0.2, 0.8, 0.7])
    ax2.bar(nomes, tempos_treino, color='lightgreen')
    ax2.set_title('Comparação - Tempo de Treinamento')
    ax2.set_ylabel('Tempo (segundos)')
    plt.xticks(rotation=45, ha='right')

    # Gráfico 3: Tempo de Previsão
    fig3 = plt.figure(figsize=(10, 6))
    ax3 = fig3.add_axes([0.1, 0.2, 0.8, 0.7])
    ax3.bar(nomes, tempos_previsao, color='salmon')
    ax3.set_title('Comparação - Tempo de Previsão')
    ax3.set_ylabel('Tempo (segundos)')
    plt.xticks(rotation=45, ha='right')

    plt.show()

    resultados = dict(zip(nomes, acuracias))
    return resultados, None
