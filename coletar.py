# ============================================================
# coletar.py - Busca noticias ambientais da internet via RSS
# Retorna uma lista de dicionarios {titulo, corpo, fonte, link}
# NAO insere nada no banco - quem decide isso e o main.py
# ============================================================

import requests
import xml.etree.ElementTree as ET
import re
import time
import urllib.parse

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                  'AppleWebKit/537.36 (KHTML, like Gecko) '
                  'Chrome/120.0.0.0 Safari/537.36',
    'Accept-Language': 'pt-BR,pt;q=0.9',
}

# Namespace do campo content:encoded (conteudo completo no RSS)
NS_CONTENT = '{http://purl.org/rss/1.0/modules/content/}'


# ============================================================
# Utilitarios
# ============================================================

def limpar_html(raw_html):
    """Remove tags HTML e entidades do texto."""
    if not raw_html:
        return ""
    cleanr = re.compile('<.*?>', re.DOTALL)
    texto = re.sub(cleanr, '', raw_html)
    texto = (texto
             .replace('&amp;', '&')
             .replace('&lt;', '<')
             .replace('&gt;', '>')
             .replace('&quot;', '"')
             .replace('&#39;', "'")
             .replace('&nbsp;', ' ')
             .replace('\xa0', ' '))
    # Remove linhas vazias em excesso
    texto = re.sub(r'\n{3,}', '\n\n', texto)
    return texto.strip()


def buscar_conteudo_url(url, timeout=12):
    """
    Tenta buscar o conteudo completo de uma URL de artigo.
    Extrai todos os paragrafos <p> do HTML da pagina.
    Retorna string com o texto ou None em caso de falha.
    """
    try:
        resp = requests.get(url, timeout=timeout, headers=HEADERS)
        if resp.status_code != 200:
            return None
        html = resp.text
        # Extrai todo texto dentro de tags <p>
        paragrafos = re.findall(r'<p[^>]*>(.*?)</p>', html, re.DOTALL | re.IGNORECASE)
        texto = ' '.join(limpar_html(p) for p in paragrafos if len(limpar_html(p)) > 40)
        return texto if len(texto) > 100 else None
    except Exception:
        return None


# ============================================================
# Leitura de feeds RSS
# ============================================================

def buscar_feed_rss(url, fonte="RSS", buscar_corpo_completo=True):
    """
    Busca noticias de um feed RSS.
    Tenta obter o corpo completo via content:encoded,
    ou fazendo scraping da URL do artigo.
    Retorna lista de {titulo, corpo, fonte, link}.
    """
    resultados = []
    try:
        resp = requests.get(url, timeout=15, headers=HEADERS)
        if resp.status_code != 200:
            print(f"  [AVISO] HTTP {resp.status_code} em {url}")
            return []

        # Registra namespaces para nao perder campos como content:encoded
        ET.register_namespace('content', 'http://purl.org/rss/1.0/modules/content/')
        root = ET.fromstring(resp.content)

        for item in root.findall('.//item'):
            titulo_el  = item.find('title')
            desc_el    = item.find('description')
            link_el    = item.find('link')
            content_el = item.find(f'{NS_CONTENT}encoded')

            titulo = titulo_el.text.strip() if titulo_el is not None and titulo_el.text else ""
            link   = link_el.text.strip()   if link_el   is not None and link_el.text   else ""

            # Prioridade do corpo: content:encoded > scraping da URL > description
            corpo = ""

            if content_el is not None and content_el.text:
                corpo = limpar_html(content_el.text)

            if len(corpo) < 100 and buscar_corpo_completo and link:
                corpo_url = buscar_conteudo_url(link)
                if corpo_url:
                    corpo = corpo_url

            if len(corpo) < 50 and desc_el is not None and desc_el.text:
                corpo = limpar_html(desc_el.text)

            if not corpo:
                corpo = titulo

            if titulo:
                resultados.append({
                    "titulo": titulo,
                    "corpo":  corpo,
                    "fonte":  fonte,
                    "link":   link,
                })

    except ET.ParseError as e:
        print(f"  [ERRO XML] {url}: {e}")
    except Exception as e:
        print(f"  [ERRO] {url}: {e}")

    return resultados


def buscar_google_news(query, max_resultados=100, buscar_corpo_completo=True):
    """
    Busca noticias via Google News RSS.
    Tenta obter corpo completo fazendo scraping dos links encontrados.
    """
    encoded = urllib.parse.quote(query)
    url = (f"https://news.google.com/rss/search?q={encoded}"
           f"&hl=pt-BR&gl=BR&ceid=BR:pt-419")
    resultados = []
    try:
        resp = requests.get(url, timeout=15, headers=HEADERS)
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.content)

        for item in root.findall('.//item')[:max_resultados]:
            titulo_el = item.find('title')
            desc_el   = item.find('description')
            link_el   = item.find('link')

            titulo = titulo_el.text.strip() if titulo_el is not None and titulo_el.text else ""
            link   = link_el.text.strip()   if link_el   is not None and link_el.text   else ""

            corpo = ""
            if buscar_corpo_completo and link:
                corpo = buscar_conteudo_url(link) or ""

            if len(corpo) < 50 and desc_el is not None and desc_el.text:
                corpo = limpar_html(desc_el.text)

            if not corpo:
                corpo = titulo

            if titulo:
                resultados.append({
                    "titulo": titulo,
                    "corpo":  corpo,
                    "fonte":  "Google News",
                    "link":   link,
                })

    except Exception as e:
        print(f"  [ERRO] Query '{query}': {e}")
    return resultados


# ============================================================
# Lista principal de feeds RSS
# ============================================================

def obter_feeds_rss():
    """
    Retorna lista de (url, nome_fonte) de todos os feeds RSS configurados.
    Inclui: agencias governamentais, portais especializados, grandes veiculos.
    """
    return [
        # --- AGENCIA BRASIL (EBC) ---
        ("https://agenciabrasil.ebc.com.br/rss/meio-ambiente/feed.xml",     "Agencia Brasil - Meio Ambiente"),
        ("https://agenciabrasil.ebc.com.br/rss/geral/feed.xml",             "Agencia Brasil - Geral"),

        # --- G1 / GLOBO ---
        ("https://g1.globo.com/rss/g1/natureza/",                           "G1 - Natureza"),
        ("https://g1.globo.com/rss/g1/meio-ambiente/",                      "G1 - Meio Ambiente"),
        ("https://g1.globo.com/rss/g1/brasil/",                             "G1 - Brasil"),

        # --- FOLHA DE S.PAULO ---
        ("https://feeds.folha.uol.com.br/ambiente/rss091.xml",              "Folha - Ambiente"),
        ("https://feeds.folha.uol.com.br/cotidiano/rss091.xml",             "Folha - Cotidiano"),

        # --- MONGABAY BRASIL ---
        ("https://brasil.mongabay.com/feed/",                               "Mongabay Brasil"),

        # --- O ECO ---
        ("https://oeco.org.br/feed/",                                       "O Eco"),

        # --- INFOAMAZONIA ---
        ("https://infoamazonia.org/feed/",                                   "InfoAmazonia"),

        # --- AMAZONIA REAL ---
        ("https://amazoniareal.com.br/feed/",                               "Amazonia Real"),

        # --- PROJETO COLABORA ---
        ("https://projetocolabora.com.br/feed/",                            "Projeto Colabora"),

        # --- CONEXAO PLANETA ---
        ("https://conexaoplaneta.com.br/feed/",                             "Conexao Planeta"),

        # --- CICLOVIVO ---
        ("https://ciclovivo.com.br/feed/",                                  "CicloVivo"),

        # --- ENVOLVERDE ---
        ("https://envolverde.com.br/feed/",                                  "Envolverde"),

        # --- ECOA (UOL) ---
        ("https://tab.uol.com.br/noticias/redacao/ecoa/rss.xml",            "Ecoa UOL"),

        # --- BBC BRASIL ---
        ("https://feeds.bbci.co.uk/portuguese/brasil/rss.xml",              "BBC Brasil"),
        ("https://feeds.bbci.co.uk/portuguese/rss.xml",                     "BBC Portuguese"),

        # --- DEUTSCHE WELLE (DW) BRASIL ---
        ("https://rss.dw.com/rdf/rss-br-brasil",                            "DW Brasil"),
        ("https://rss.dw.com/rdf/rss-br-ciencia-e-tecnologia",              "DW Brasil - Ciencia"),

        # --- UOL NOTICIAS ---
        ("https://rss.uol.com.br/feed/noticias.htm",                        "UOL Noticias"),

        # --- REUTERS BRASIL (geral - cobre meio ambiente) ---
        ("https://feeds.reuters.com/reuters/BRTopNews",                     "Reuters Brasil"),

        # --- GREENPEACE BRASIL ---
        ("https://www.greenpeace.org/brasil/feed/",                         "Greenpeace Brasil"),

        # --- INSTITUTO SOCIOAMBIENTAL (ISA) ---
        ("https://www.socioambiental.org/pt-br/rss.xml",                    "Instituto Socioambiental"),

        # --- WWF BRASIL ---
        ("https://www.wwf.org.br/informacoes/noticias/?rss=1",              "WWF Brasil"),

        # --- OBSERVATORIO DO CLIMA ---
        ("https://www.oc.eco.br/feed/",                                     "Observatorio do Clima"),

        # --- IMAZON ---
        ("https://imazon.org.br/feed/",                                     "Imazon"),

        # --- IPAM ---
        ("https://ipam.org.br/feed/",                                       "IPAM Amazonia"),

        # --- SOS MATA ATLANTICA ---
        ("https://www.sosma.org.br/feed/",                                  "SOS Mata Atlantica"),

        # --- WRI BRASIL ---
        ("https://wribrasil.org.br/feed/",                                  "WRI Brasil"),

        # --- INSTITUTO AKATU ---
        ("https://www.akatu.org.br/feed/",                                  "Instituto Akatu"),
    ]


# ============================================================
# Funcao principal de coleta
# ============================================================

def buscar_todas_noticias():
    """
    Busca noticias ambientais de todas as fontes configuradas:
    - Feeds RSS diretos (com corpo completo quando possivel)
    - Google News por termos especificos (positivos e negativos)
    Retorna lista de {titulo, corpo, fonte, link} sem duplicatas por titulo.
    """
    todas = []
    titulos_vistos = set()

    def adicionar(lista):
        for n in lista:
            titulo = n.get('titulo', '').strip()
            if titulo and titulo not in titulos_vistos:
                titulos_vistos.add(titulo)
                todas.append(n)

    # ==========================================================
    # FASE 1: Feeds RSS diretos (com extracao de corpo completo)
    # ==========================================================
    feeds = obter_feeds_rss()
    print(f"\n=== FASE 1: Feeds RSS diretos ({len(feeds)} fontes) ===")
    for feed_url, nome_fonte in feeds:
        print(f"  [{nome_fonte}] {feed_url}")
        items = buscar_feed_rss(feed_url, fonte=nome_fonte, buscar_corpo_completo=True)
        adicionar(items)
        print(f"  -> {len(items)} noticias | Total acumulado: {len(todas)}")
        time.sleep(0.8)  # Respeita rate limit

    # ==========================================================
    # FASE 2: Google News por termos especificos (equilibrado)
    # ==========================================================
    print("\n=== FASE 2: Google News por termos especificos ===")
    queries = [
        # --- TRAGÉDIAS HISTÓRICAS ---
        "tragédia brumadinho rompimento barragem destruição",
        "recuperação ambiental brumadinho reparações vale",
        "tragédia mariana desastre ambiental rio doce",
        "revitalização rio doce mariana reflorestamento",
        "enchente histórica tragédia rio grande do sul 2024",
        "reconstrução prevenção enchentes rio grande do sul",
        "tragédia petrópolis deslizamento chuvas",
        "obras contenção encostas prevenção deslizamentos",

        # --- AMAZÔNIA ---
        "seca histórica amazônia rios secos peixes mortos",
        "proteção preservação rios amazônia comunidades",
        "desmatamento amazônia destruição floresta ilegal",
        "redução desmatamento amazônia ibama operação",
        "garimpo ilegal amazônia indígenas ameaça",
        "expulsão garimpeiros terra indígena yanomami",
        "incêndio florestal amazônia destruição",
        "combate incêndios florestais brigada bombeiros",

        # --- QUEIMADAS ---
        "queimadas pantanal destruição animais mortos",
        "combate queimadas pantanal brigadistas",
        "queimadas cerrado fumaça cidades",
        "prevenção queimadas cerrado educação ambiental",
        "incêndio parque nacional destruição",
        "recuperação área queimada reflorestamento",

        # --- DESMORONAMENTO / DESLIZAMENTO ---
        "deslizamento de terra tragédia mortes",
        "obras contenção encostas risco deslizamento",
        "desabamento chuva destruição casas",
        "alerta deslizamento cemaden prevenção",

        # --- ALAGAMENTO / ENCHENTES ---
        "alagamentos enchentes destruição chuvas brasil",
        "obras drenagem infraestrutura prevenção enchentes",
        "inundação casas desabrigados tragédia",
        "sistemas alerta cheias monitoramento rios",

        # --- CRISE HÍDRICA ---
        "crise hídrica racionamento abastecimento água",
        "recuperação reservatórios chuvas abastecimento",
        "seca reservatório nível baixo",
        "dessalinização reuso água tecnologia hídrica",

        # --- SECA / ESCASSEZ ---
        "seca extrema nordeste estiagem agricultor prejuízo",
        "convivência seca cisternas nordeste programa",
        "escassez chuvas reservatórios vazios",
        "captação água chuva tecnologia adaptação seca",

        # --- DESMATAMENTO GERAL ---
        "desmatamento ilegal madeireiro embargo ibama",
        "reflorestamento plantio árvores mata atlântica",
        "desmatamento cerrado soja agropecuária",
        "restauração cerrado nascentes água",

        # --- CRIMES AMBIENTAIS ---
        "crime ambiental poluição rio denúncia",
        "operação policia federal crime ambiental preso",
        "tráfico animais silvestres apreensão ibama",
        "fauna silvestre resgatada animais soltos natureza",
        "mineração ilegal rio poluição mercúrio",
        "fiscalização ambiental ibama embargo",

        # --- MULTAS E PUNIÇÕES ---
        "multa ambiental ibama empresa crime",
        "condenação crime ambiental tribunal",
        "impunidade crime ambiental prescrição",
        "empresa multada dano ambiental reparação",

        # --- POSITIVOS: POLÍTICAS E ACORDOS ---
        "acordo climático cop brasil meta carbono",
        "fundo amazônia doação preservação",
        "política pública meio ambiente aprovada",
        "energia renovável solar eólica crescimento brasil",
        "transição energética sustentabilidade brasil",

        # --- POSITIVOS: CONSERVAÇÃO ---
        "unidade conservação criada parque nacional",
        "espécie ameaçada salva programa reprodução",
        "tartaruga marinha preservação tamar",
        "onça pintada conservação ecoturismo",
        "biodiversidade descoberta nova espécie brasil",
        "demarcação terra indígena proteção floresta",
    ]

    for query in queries:
        print(f"  Buscando: '{query}'")
        # buscar_corpo_completo=False no Google News para ser mais rapido
        # (os feeds RSS ja trazem o corpo completo)
        items = buscar_google_news(query, max_resultados=50, buscar_corpo_completo=False)
        adicionar(items)
        print(f"  -> {len(items)} resultados | Total: {len(todas)}")
        time.sleep(1.2)  # Respeita rate limit do Google

    print(f"\n=== COLETA FINALIZADA: {len(todas)} noticias unicas encontradas ===")
    return todas
