# ============================================================
# coletar.py - Busca noticias ambientais da internet via RSS
# Retorna uma lista de dicionarios {titulo, corpo}
# NAO insere nada no banco - quem decide isso e o usuario no main.py
# ============================================================

import requests
import xml.etree.ElementTree as ET
import re
import time
import urllib.parse


def limpar_html(raw_html):
    """Remove tags HTML e entidades do texto."""
    if not raw_html:
        return ""
    cleanr = re.compile('<.*?>')
    texto = re.sub(cleanr, '', raw_html)
    texto = (texto
             .replace('&amp;', '&')
             .replace('&lt;', '<')
             .replace('&gt;', '>')
             .replace('&quot;', '"')
             .replace('&#39;', "'"))
    return texto.strip()


def buscar_feed_rss(url):
    """Busca noticias de um feed RSS generico e retorna lista de {titulo, corpo}."""
    resultados = []
    try:
        resp = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        if resp.status_code != 200:
            print(f"  [AVISO] HTTP {resp.status_code} em {url}")
            return []
        root = ET.fromstring(resp.content)
        for item in root.findall('.//item'):
            titulo = item.find('title')
            desc   = item.find('description')
            titulo_texto = titulo.text if titulo is not None else ""
            desc_texto   = limpar_html(desc.text) if desc is not None and desc.text else ""
            corpo = desc_texto if len(desc_texto) > 20 else titulo_texto
            if titulo_texto:
                resultados.append({"titulo": titulo_texto, "corpo": corpo})
    except Exception as e:
        print(f"  [ERRO] Feed {url}: {e}")
    return resultados


def buscar_google_news(query, max_resultados=20):
    """Busca noticias via Google News RSS em portugues do Brasil."""
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    resultados = []
    try:
        resp = requests.get(url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
        if resp.status_code != 200:
            print(f"  [AVISO] HTTP {resp.status_code} para query '{query}'")
            return []
        root = ET.fromstring(resp.content)
        for item in root.findall('.//item')[:max_resultados]:
            titulo = item.find('title')
            desc   = item.find('description')
            titulo_texto = titulo.text if titulo is not None else ""
            desc_texto   = limpar_html(desc.text) if desc is not None and desc.text else ""
            corpo = desc_texto if len(desc_texto) > 20 else titulo_texto
            if titulo_texto:
                resultados.append({"titulo": titulo_texto, "corpo": corpo})
    except Exception as e:
        print(f"  [ERRO] Query '{query}': {e}")
    return resultados


def buscar_todas_noticias():
    """
    Busca noticias ambientais de RSS diretos e Google News.
    Retorna lista de {titulo, corpo} sem duplicatas (por titulo).
    Nao salva nada no banco — so retorna os dados para o main.py decidir.
    """
    todas = []
    titulos_vistos = set()

    def adicionar(lista):
        for n in lista:
            titulo = n['titulo'].strip()
            if titulo and titulo not in titulos_vistos:
                titulos_vistos.add(titulo)
                todas.append(n)

    # --- FASE 1: Feeds RSS diretos ---
    print("\n=== FASE 1: Feeds RSS diretos (G1, Folha) ===")
    feeds = [
        "https://g1.globo.com/rss/g1/natureza/",
        "https://g1.globo.com/rss/g1/meio-ambiente/",
        "https://feeds.folha.uol.com.br/ambiente/rss091.xml",
    ]
    for feed_url in feeds:
        print(f"  Lendo: {feed_url}")
        items = buscar_feed_rss(feed_url)
        adicionar(items)
        print(f"  -> {len(items)} noticias | Total: {len(todas)}")
        time.sleep(0.3)

    # --- FASE 2: Google News por termo ---
    print("\n=== FASE 2: Google News por termos ambientais ===")
    queries = [
        # Negativos
        "desmatamento amazonia brasil",
        "queimadas cerrado 2024",
        "incendio florestal brasil",
        "desastre ambiental brasil",
        "poluicao rios brasil",
        "crimes ambientais ibama",
        "mineracao ilegal amazonia",
        "seca extrema brasil",
        "enchente brasil 2024",
        "contaminacao agua brasil",
        "extincao especies animais brasil",
        "derramamento petroleo litoral",
        "rompimento barragem mineracao",
        "mudancas climaticas brasil",
        "crise hidrica abastecimento",
        "queimadas pantanal destruicao",
        "pesca ilegal fauna marinha",
        "agrotoxicos contaminacao solo",
        "lixo plastico oceano brasil",
        # Positivos
        "reflorestamento cerrado recuperacao",
        "energia renovavel brasil sustentavel",
        "preservacao ambiental sucesso",
        "unidade conservacao criada",
        "programa reflorestamento amazonia",
        "energia solar crescimento brasil",
        "reciclagem sustentabilidade brasil",
        "fauna silvestre resgatada salva",
        "reserva ecologica cerrado protecao",
        "recuperacao nascentes agua",
        "tecnologia verde sustentavel brasil",
        "acordo climatico paris brasil",
        "reducao emissoes carbono",
        "plantio arvores mata atlantica",
        "educacao ambiental escola brasil",
    ]

    for query in queries:
        print(f"  Buscando: '{query}'")
        items = buscar_google_news(query, max_resultados=20)
        adicionar(items)
        print(f"  -> {len(items)} resultados | Total: {len(todas)}")
        time.sleep(1)  # Respeita rate limit do Google

    print(f"\nColeta finalizada: {len(todas)} noticias unicas encontradas.")
    return todas
