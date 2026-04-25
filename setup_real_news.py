import requests
import xml.etree.ElementTree as ET
from database import NewsDatabase
import re
import time
import urllib.parse

def clean_html(raw_html):
    if not raw_html: return ""
    cleanr = re.compile('<.*?>')
    cleantext = re.sub(cleanr, '', raw_html)
    # Remove entidades HTML
    cleantext = cleantext.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"').replace('&#39;', "'")
    return cleantext.strip()

def fetch_google_news(query, max_results=500):
    """Busca noticias via Google News RSS (em portugues do Brasil)."""
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    
    results = []
    try:
        resp = requests.get(url, timeout=15, headers={'User-Agent': 'Mozilla/5.0'})
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code} para query '{query}'")
            return []
        root = ET.fromstring(resp.content)
        items = root.findall('.//item')
        for item in items[:max_results]:
            title = item.find('title')
            desc = item.find('description')
            title_text = title.text if title is not None else ""
            desc_text = clean_html(desc.text) if desc is not None and desc.text else ""
            
            # Usa a descricao se tiver conteudo, senao usa o titulo
            corpo = desc_text if len(desc_text) > 20 else title_text
            
            if title_text:
                results.append({
                    "titulo": title_text,
                    "corpo": corpo
                })
    except Exception as e:
        print(f"  Erro na query '{query}': {e}")
    return results

def fetch_rss_feed(url):
    """Busca noticias de um feed RSS generico."""
    results = []
    try:
        resp = requests.get(url, timeout=10, headers={'User-Agent': 'Mozilla/5.0'})
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.content)
        items = root.findall('.//item')
        for item in items:
            title = item.find('title')
            desc = item.find('description')
            title_text = title.text if title is not None else ""
            desc_text = clean_html(desc.text) if desc is not None and desc.text else ""
            corpo = desc_text if len(desc_text) > 20 else title_text
            if title_text:
                results.append({
                    "titulo": title_text,
                    "corpo": corpo
                })
    except Exception as e:
        print(f"  Erro no feed {url}: {e}")
    return results

def run():
    db = NewsDatabase()
    if not db.connect():
        print("Falha ao conectar no DB.")
        return
        
    print("Limpando banco de dados atual...")
    db.collection.delete_many({})
    
    all_news = []
    seen_titles = set()
    
    def add_news(news_list):
        for n in news_list:
            title = n['titulo'].strip()
            if title and title not in seen_titles:
                seen_titles.add(title)
                all_news.append(n)
    
    # ========== FASE 1: RSS Feeds diretos (G1, Folha) ==========
    print("\n=== FASE 1: Feeds RSS diretos ===")
    rss_feeds = [
        "https://g1.globo.com/rss/g1/natureza/",
        "https://g1.globo.com/rss/g1/meio-ambiente/",
        "https://feeds.folha.uol.com.br/ambiente/rss091.xml",
    ]
    
    for feed_url in rss_feeds:
        print(f"Lendo feed: {feed_url}")
        items = fetch_rss_feed(feed_url)
        add_news(items)
        print(f"  -> {len(items)} noticias | Total acumulado: {len(all_news)}")
        time.sleep(0.3)
    
    # ========== FASE 2: Google News RSS com termos ambientais ==========
    print("\n=== FASE 2: Google News (Buscas por temas ambientais) ===")
    
    # Termos variados para maximizar o volume e a diversidade
    search_queries = [
        # Negativos - Desastres e destruicao
        "desmatamento amazonia brasil",
        "queimadas cerrado 2024",
        "incendio florestal brasil",
        "desastre ambiental brasil",
        "poluicao rios brasil",
        "crimes ambientais ibama",
        "mineracao ilegal amazonia",
        "seca extrema brasil",
        "enchente rio grande do sul",
        "contaminacao agua brasil",
        "extincao especies animais brasil",
        "derramamento petroleo litoral",
        "rompimento barragem mineracao",
        "mudancas climaticas brasil impacto",
        "crise hidrica abastecimento",
        "queimadas pantanal destruicao",
        "desmatamento ilegal cerrado",
        "pesca ilegal fauna marinha",
        "agrotoxicos contaminacao solo",
        "lixo plastico oceano brasil",
        
        # Positivos - Preservacao e avancos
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
    
    for query in search_queries:
        if len(all_news) >= 2500:  # Busca um pouco mais para compensar duplicatas
            break
        print(f"Buscando: '{query}'")
        items = fetch_google_news(query)
        add_news(items)
        print(f"  -> {len(items)} resultados | Total acumulado: {len(all_news)}")
        time.sleep(1)  # Respeitar rate limit do Google
    
    print(f"\n=== RESULTADO FINAL ===")
    print(f"Total de noticias reais unicas capturadas: {len(all_news)}")
    
    if all_news:
        # Inserir em lotes de 500 para nao estourar o MongoDB
        batch_size = 500
        for i in range(0, len(all_news), batch_size):
            batch = all_news[i:i+batch_size]
            db.collection.insert_many(batch)
            print(f"Lote {i//batch_size + 1} inserido ({len(batch)} noticias)")
        print("Banco de dados populado com sucesso!")
    else:
        print("Nenhuma noticia foi encontrada.")
        
if __name__ == '__main__':
    run()
