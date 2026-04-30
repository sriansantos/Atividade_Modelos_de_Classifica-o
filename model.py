# ============================================================
# model.py - Análise de Sentimentos com IA
# Estilo: igual ao exemplo TFLearn/Titanic
# Cada etapa é explícita e visível, sem abstrações escondidas
# ============================================================

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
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
stop_words = nltk.corpus.stopwords.words('portuguese')

modelo = None           # O modelo treinado (equivalente ao model = tflearn.DNN(net))
vectorizer_fit = None   # O vectorizer já ajustado (para usar no predict)
treinado = False        # Flag se o modelo foi treinado
algoritmo_nome = None   # Nome do algoritmo usado no último treino
acuracia_treino_global = 0.0  # Acurácia nos dados de treino
acuracia_teste_global = 0.0   # Acurácia nos dados de teste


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
    'despoluir', 'despoluição', 'revitalização', 'queda histórica', 'diminuição histórica',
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
    'lixo', 'esgoto', 'resíduos tóxicos',
]


# ============================================================
# Etapa 1: Pré-processar os dados
# (equivalente ao preprocess() do exemplo Titanic)
# ============================================================
def preprocess(texto):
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


# ============================================================
# Etapa 2: Carregar dados do MongoDB
# (equivalente ao load_csv() / titanic.download_dataset() do Titanic)
# ============================================================
def carregar_dados(db):
    """Busca notícias classificadas diretamente do MongoDB."""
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
    return textos, sentimentos


# ============================================================
# Etapa 3: Construir e Treinar a Rede Neural
# (equivalente ao model.fit() do exemplo Titanic)
# ============================================================
def treinar(db, algoritmo="MLP"):
    """Treina o modelo buscando dados diretamente do MongoDB."""
    global modelo, vectorizer_fit, treinado
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.svm import SVC
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline

    # Mapa de todos os algoritmos disponíveis
    ALGOS = {
        'GaussianNB':         GaussianNB(),
        'MLP':                MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42),
        'DecisionTree':       DecisionTreeClassifier(random_state=42),
        'KNN':                KNeighborsClassifier(),
        'LogisticRegression': LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'LDA':                LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto'),
        'SVM':                SVC(random_state=42, probability=True),
        'RandomForest':       RandomForestClassifier(n_estimators=100, random_state=42),
        'AdaBoost':           AdaBoostClassifier(random_state=42),
        'QDA':                Pipeline([('pca', PCA(n_components=50)), ('qda', QuadraticDiscriminantAnalysis(reg_param=0.3))]),
    }

    # Algoritmos que precisam de matriz densa (não esparsa)
    PRECISA_DENSO = {'GaussianNB', 'LDA', 'QDA'}

    if algoritmo not in ALGOS:
        print(f"[AVISO] Algoritmo '{algoritmo}' desconhecido. Usando MLP.")
        algoritmo = 'MLP'

    # Passo 3.1: Carregar dados
    textos, sentimentos = carregar_dados(db)

    if len(set(sentimentos)) < 2:
        print("Aviso: Necessário pelo menos 2 classes (Positivo e Negativo) para treinar.")
        return False

    # Passo 3.2: Pré-processar (stemming + negação)
    print("Aplicando stemming e tratamento de negação...")
    textos_processados = [preprocess(t) for t in textos]

    # Passo 3.3: Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        textos_processados, sentimentos, test_size=0.33, random_state=42
    )

    # Passo 3.4: Vetorizar com TF-IDF
    print("Transformando textos em vetores numéricos (TF-IDF)...")
    vectorizer_fit = TfidfVectorizer(
        ngram_range=(1, 3),
        stop_words=stop_words,
        max_df=0.9,
        min_df=1,
        max_features=5000
    )
    X_train_tfidf = vectorizer_fit.fit_transform(X_train)
    X_test_tfidf  = vectorizer_fit.transform(X_test)
    print(f"Resultado TF-IDF: {X_train_tfidf.shape[0]} textos x {X_train_tfidf.shape[1]} features")

    # Converte para denso se o algoritmo precisar
    if algoritmo in PRECISA_DENSO:
        X_train_fit = X_train_tfidf.toarray()
        X_test_fit  = X_test_tfidf.toarray()
    else:
        X_train_fit = X_train_tfidf
        X_test_fit  = X_test_tfidf

    # Passo 3.5: Selecionar e treinar o algoritmo escolhido
    print(f"Treinando com algoritmo: {algoritmo}...")
    modelo = ALGOS[algoritmo]
    modelo.fit(X_train_fit, y_train)

    # Passo 3.6: Validação
    acuracia_treino = modelo.score(X_train_fit, y_train)
    acuracia_teste  = modelo.score(X_test_fit,  y_test)
    print(f"\nAcurácia com dados de treinamento: {acuracia_treino:.4%}")
    print(f"Acurácia com dados de teste:       {acuracia_teste:.4%}")

    # Salva informações globais para serem consultadas no teste manual
    global algoritmo_nome, acuracia_treino_global, acuracia_teste_global
    algoritmo_nome         = algoritmo
    acuracia_treino_global = acuracia_treino
    acuracia_teste_global  = acuracia_teste

    treinado = True
    print(f"\n[OK] Modelo '{algoritmo}' treinado com sucesso!")
    return True


# ============================================================
# Etapa 4: Predição
# (equivalente ao model.predict() do exemplo Titanic)
# ============================================================
def prever(texto):
    """
    Prediz o sentimento de um texto.
    Retorna (label, prob_positivo, prob_negativo).
    Quando a IA não está treinada, usa léxico de palavras-chave.
    """

    if not treinado:
        label = _palpite_simples(texto)
        return label, 0.0, 0.0

    # Passo 4.1: Pré-processa o texto
    texto_processado = preprocess(texto)

    # Passo 4.2: Transforma em vetor numérico usando o MESMO vectorizer do treino
    X = vectorizer_fit.transform([texto_processado])

    # Se o algoritmo precisar de matriz densa (GaussianNB, LDA, QDA)
    try:
        label = modelo.predict(X)[0]
        probs = modelo.predict_proba(X)[0]
    except TypeError:
        # Alguns modelos pipelines precisam de .toarray()
        X_denso = X.toarray()
        label = modelo.predict(X_denso)[0]
        probs = modelo.predict_proba(X_denso)[0]

    # As classes podem estar em qualquer ordem; descobre a ordem
    classes = list(modelo.classes_) if hasattr(modelo, 'classes_') else ['Negativo', 'Positivo']
    idx_pos = classes.index('Positivo') if 'Positivo' in classes else 1
    idx_neg = classes.index('Negativo') if 'Negativo' in classes else 0

    prob_pos = probs[idx_pos]
    prob_neg = probs[idx_neg]

    return label, prob_pos, prob_neg


def _palpite_simples(texto):
    """Cold Start: usa palavras-chave quando não tem modelo treinado."""
    texto = texto.lower()
    pos = sum(1 for p in palavras_positivas if p in texto)
    neg = sum(1 for p in palavras_negativas if p in texto)
    return "Positivo" if pos > neg else "Negativo"


# ============================================================
# Etapa 5: Benchmark (comparar algoritmos)
# (equivalente ao model.evaluate() do exemplo Titanic, mas para múltiplos modelos)
# ============================================================
def comparar_modelos(db):
    """Compara múltiplos algoritmos. Busca dados direto do MongoDB."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.svm import SVC
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    import time
    import matplotlib.pyplot as plt

    # Passo 5.1: Carregar dados do MongoDB
    textos, sentimentos = carregar_dados(db)

    if len(set(sentimentos)) < 2:
        return None, "Aviso: Necessário pelo menos 2 classes (Positivo e Negativo) para testar."

    # Passo 5.2: Pré-processar
    print("Aplicando stemming e tratamento de negação...")
    textos_processados = [preprocess(t) for t in textos]

    # Passo 5.3: Dividir em treino (70%) e teste (30%)
    print("Dividindo dados: 70% treino / 30% teste...")
    X_train, X_test, y_train, y_test = train_test_split(
        textos_processados, sentimentos, test_size=0.30, random_state=42
    )
    print(f"Treino: {len(X_train)} amostras | Teste: {len(X_test)} amostras")

    # Passo 5.4: Vetorizar com TF-IDF
    print("Vetorizando com TF-IDF...")
    vec = TfidfVectorizer(ngram_range=(1, 3), stop_words=stop_words,
                          max_df=0.9, min_df=1, max_features=5000)
    X_train_tfidf = vec.fit_transform(X_train)
    X_test_tfidf  = vec.transform(X_test)

    # Versão densa (necessário para GaussianNB, LDA, QDA)
    X_train_denso = X_train_tfidf.toarray()
    X_test_denso  = X_test_tfidf.toarray()

    # Passo 5.5: Definir os algoritmos a comparar
    algos = {
        'GaussianNB':          GaussianNB(),
        'MLP (Rede Neural)':   MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, early_stopping=False, random_state=42),
        'DecisionTree':        DecisionTreeClassifier(random_state=42),
        'KNN':                 KNeighborsClassifier(),
        'Reg. Logística':      LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'),
        'LDA':                 LinearDiscriminantAnalysis(solver='eigen', shrinkage='auto'),
        'SVM':                 SVC(random_state=42),
        'RandomForest':        RandomForestClassifier(n_estimators=100, random_state=42),
        'AdaBoost':            AdaBoostClassifier(random_state=42),
        'QDA':                 Pipeline([('pca', PCA(n_components=50)), ('qda', QuadraticDiscriminantAnalysis(reg_param=0.3))]),
    }

    precisa_denso = ['GaussianNB', 'LDA', 'QDA']

    nomes = list(algos.keys())
    acuracias = []
    tempos_treino = []
    tempos_previsao = []

    # Passo 5.6: Treinar, prever e medir cada algoritmo (fit -> predict -> score)
    print("\n--- Treinando cada modelo ---")
    for nome, algo in algos.items():
        x_tr = X_train_denso if nome in precisa_denso else X_train_tfidf
        x_te = X_test_denso  if nome in precisa_denso else X_test_tfidf

        try:
            t0 = time.time()
            algo.fit(x_tr, y_train)         # <-- fit (treino)
            tt = time.time() - t0

            t0 = time.time()
            algo.predict(x_te)              # <-- predict (previsão)
            tp = time.time() - t0

            acc = algo.score(x_te, y_test)  # <-- score (acurácia)

            tempos_treino.append(tt)
            tempos_previsao.append(tp)
            acuracias.append(acc)
            print(f"  -> {nome}: Acurácia={acc:.2%} | Treino={tt:.4f}s | Previsão={tp:.4f}s")

        except Exception as e:
            print(f"  -> {nome} FALHOU: {e}")
            tempos_treino.append(0)
            tempos_previsao.append(0)
            acuracias.append(0)

    # Passo 5.7: Gráficos com Matplotlib
    print("\nAbrindo gráficos (feche as janelas para continuar)...")

    fig1 = plt.figure(figsize=(10, 6))
    ax1  = fig1.add_axes([0.1, 0.2, 0.8, 0.7])
    ax1.bar(nomes, acuracias, color='skyblue')
    ax1.set_title('Comparação - Acurácia')
    ax1.set_ylabel('Acurácia')
    plt.xticks(rotation=45, ha='right')

    fig2 = plt.figure(figsize=(10, 6))
    ax2  = fig2.add_axes([0.1, 0.2, 0.8, 0.7])
    ax2.bar(nomes, tempos_treino, color='lightgreen')
    ax2.set_title('Comparação - Tempo de Treinamento')
    ax2.set_ylabel('Tempo (segundos)')
    plt.xticks(rotation=45, ha='right')

    fig3 = plt.figure(figsize=(10, 6))
    ax3  = fig3.add_axes([0.1, 0.2, 0.8, 0.7])
    ax3.bar(nomes, tempos_previsao, color='salmon')
    ax3.set_title('Comparação - Tempo de Previsão')
    ax3.set_ylabel('Tempo (segundos)')
    plt.xticks(rotation=45, ha='right')

    plt.show()

    resultados = dict(zip(nomes, acuracias))
    return resultados, None
