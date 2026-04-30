# ============================================================
# classificar_banco.py
# Script separado e facil de apagar.
# Le o arquivo backup_banco.json, classifica cada noticia
# automaticamente por palavras-chave (Positivo ou Negativo)
# e atualiza o campo 'sentiment' no MongoDB Atlas.
# ============================================================

import json
from database import NewsDatabase

# ==============================================================
# DICIONARIO DE PALAVRAS-CHAVE
# Quanto mais palavras baterem, mais confiante a classificacao.
# ==============================================================

PALAVRAS_NEGATIVAS = [
    # Desastres e Tragédias
    "tragédia", "tragedia", "desastre", "calamidade", "catástrofe",
    "brumadinho", "mariana", "rio doce",
    # Mortalidade e Sofrimento
    "morte", "mortes", "morto", "mortos", "vítima", "vítimas", "ferido", "feridos",
    "desaparecido", "desaparecidos", "óbito", "óbitos",
    # Alagamento / Enchentes
    "enchente", "inundação", "inundações", "alagamento", "alagamentos",
    "transbordamento", "cheia", "transbordou",
    # Deslizamento
    "deslizamento", "desmoronamento", "desabamento", "landslide", "queda de terra",
    # Queimadas e Incêndios
    "queimada", "queimadas", "incêndio florestal", "incendio florestal", "fogo",
    "chamas", "destruição por fogo", "fumaça", "fumaça tóxica",
    # Seca e Escassez
    "seca", "estiagem", "escassez", "racionamento", "falta de água",
    "crise hídrica", "crise hidrica", "reservatório baixo",
    # Desmatamento
    "desmatamento", "devastação", "derrubada de árvores", "desmatado",
    "área degradada", "floresta destruída",
    # Crimes Ambientais
    "crime ambiental", "garimpo ilegal", "mineração ilegal", "invasão",
    "poluição", "contaminação", "despejo ilegal", "lixo tóxico",
    "derramamento", "queimada criminosa", "madeireiro ilegal",
    # Impunidade e Falhas
    "impunidade", "impune", "falha", "omissão", "negligência",
    # Extinção e Ameaças
    "extinção", "extinção de espécies", "ameaçada", "espécie ameaçada",
    "perigo de extinção", "animal morto",
    # Clima Negativo
    "aquecimento global", "mudança climática", "colapso climático",
    "emissão de carbono",
]

PALAVRAS_POSITIVAS = [
    # Ações e Operações de Proteção
    "apreensão", "operação", "fiscalização", "multa", "preso", "prisão",
    "detido", "condenado", "autuado", "apreendido",
    "ibama", "polícia ambiental", "força tarefa",
    # Recuperação e Reparação
    "recuperação", "recuperar", "recuperado", "reparação", "restauração",
    "reflorestamento", "replantio", "renaturalização", "revegetação",
    "despoluição", "descontaminação",
    # Preservação e Proteção
    "preservação", "conservação", "proteção", "unidade de conservação",
    "reserva", "parque nacional", "área protegida", "criação de reserva",
    "demarcação", "terra indígena",
    # Vitória, Conquistas e Acordos
    "vitória", "conquista", "aprovado", "acordo", "meta ambiental",
    "redução do desmatamento", "redução de queimadas",
    "fundo amazônia", "doação ambiental", "financiamento verde",
    # Energia e Sustentabilidade
    "energia renovável", "energia solar", "energia eólica", "sustentabilidade",
    "transição energética", "baixo carbono",
    # Animais Resgatados
    "resgate", "resgatado", "animal salvo", "fauna resgatada",
    "solto na natureza", "reabilitação de animais",
    # Conscientização e Pesquisa
    "pesquisa", "descoberta científica", "monitoramento", "estudo",
    "educação ambiental", "conscientização", "sensibilização",
    # Legislação Positiva
    "lei ambiental", "aprovação de lei", "política pública", "plano climático",
    "acordo de paris", "cop",
    # Otimismo e Crescimento
    "crescimento", "aumento de biodiversidade", "espécie descoberta",
    "florestamento", "área verde", "boa notícia", "avanço",
]


def classificar_noticia(titulo: str, corpo: str) -> tuple[str, int]:
    """
    Analisa o titulo e o corpo de uma noticia e retorna (sentimento, pontuacao).
    Pontuacao positiva = Positivo, negativa = Negativo.
    """
    texto = (titulo + " " + corpo).lower()

    pontos = 0
    for palavra in PALAVRAS_NEGATIVAS:
        if palavra.lower() in texto:
            pontos -= 1

    for palavra in PALAVRAS_POSITIVAS:
        if palavra.lower() in texto:
            pontos += 1

    if pontos >= 0:
        return "Positivo", pontos
    else:
        return "Negativo", pontos


def main():
    print("=" * 60)
    print("  CLASSIFICADOR E IMPORTADOR DE NOTICIAS (backup_banco.json)")
    print("=" * 60)

    # --- 1. Carrega o arquivo JSON ---
    try:
        with open("backup_banco.json", "r", encoding="utf-8") as f:
            noticias = json.load(f)
        print(f"\n[OK] Arquivo 'backup_banco.json' carregado com {len(noticias)} noticias.")
    except FileNotFoundError:
        print("\n[ERRO] Arquivo 'backup_banco.json' nao encontrado.")
        print("       Execute primeiro o 'exportar_banco.py' para gerar o backup.")
        return
    except json.JSONDecodeError as e:
        print(f"\n[ERRO] O arquivo JSON esta corrompido: {e}")
        return

    # --- 2. Conecta ao MongoDB ---
    print("\n[...] Conectando ao MongoDB Atlas...")
    db = NewsDatabase()
    if not db.connect():
        print("\n[ERRO CRITICO] Nao foi possivel conectar ao banco de dados.")
        return

    # --- 3. Classifica e insere ---
    total        = len(noticias)
    inseridos    = 0
    atualizados  = 0
    duplicadas   = 0
    positivos    = 0
    negativos    = 0

    print(f"\n[...] Processando {total} noticias do JSON...\n")

    for i, noticia in enumerate(noticias, 1):
        titulo  = noticia.get("titulo", "")
        corpo   = noticia.get("corpo", "")

        # Classifica o sentimento
        sentiment_existente = noticia.get("sentiment")
        if sentiment_existente in ("Positivo", "Negativo"):
            sentimento = sentiment_existente
            pontuacao  = 0
        else:
            sentimento, pontuacao = classificar_noticia(titulo, corpo)

        # Prepara o documento (sem o _id do JSON antigo, deixa o MongoDB gerar um novo)
        doc_para_inserir = {
            "titulo":            titulo,
            "corpo":             corpo,
            "sentiment":         sentimento,
            "auto_pontuacao":    pontuacao,
            "auto_classificado": True
        }
        # Preserva outros campos que possam existir (fonte, data, etc)
        for campo in noticia:
            if campo not in ("_id", "titulo", "corpo", "sentiment"):
                doc_para_inserir[campo] = noticia[campo]

        try:
            # Verifica duplicata pelo titulo
            existe = db.collection.find_one({"titulo": titulo})
            if existe:
                # Atualiza o sentiment do existente
                db.collection.update_one(
                    {"titulo": titulo},
                    {"$set": {
                        "sentiment":         sentimento,
                        "auto_pontuacao":    pontuacao,
                        "auto_classificado": True
                    }}
                )
                duplicadas += 1
            else:
                db.collection.insert_one(doc_para_inserir)
                inseridos += 1

            if sentimento == "Positivo":
                positivos += 1
            else:
                negativos += 1

        except Exception as e:
            print(f"\n  [ERRO] Noticia '{titulo[:50]}...': {e}")

        # Progresso a cada 50 noticias ou na ultima
        if i % 50 == 0 or i == total:
            pct = (i / total) * 100
            print(f"  [{i:>4}/{total}] ({pct:.1f}%) | Inseridas: {inseridos} | Atualizadas: {duplicadas} | Pos: {positivos} | Neg: {negativos}")

    # --- 4. Resumo Final ---
    print("\n" + "=" * 60)
    print("  RESUMO FINAL")
    print("=" * 60)
    print(f"  Total de noticias no JSON       : {total}")
    print(f"  Novas inseridas no banco        : {inseridos}")
    print(f"  Duplicadas (sentiment atualizado): {duplicadas}")
    print(f"  -> Classificadas POSITIVO        : {positivos}")
    print(f"  -> Classificadas NEGATIVO        : {negativos}")
    print("=" * 60)
    print("\n[CONCLUIDO] Agora voce pode treinar a IA pela opcao 2 do menu principal!")


if __name__ == "__main__":
    main()
