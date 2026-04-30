import os
import json
from database import NewsDatabase

def export_db_to_json(output_file="backup_banco.json"):
    print("=== EXPORTADOR DE DADOS DO MONGODB ===")
    print("Conectando ao banco de dados...")
    db = NewsDatabase()
    
    if not db.connect():
        print("\n[ERRO CRITICO] Nao foi possivel conectar ao banco de dados para exportacao.")
        return

    try:
        if db.local_mode:
            print("\n[AVISO] O banco esta em modo local. Os dados ja estao no arquivo 'noticias_local.json'.")
            return
            
        print("\nBuscando todos os documentos no banco...")
        cursor = db.collection.find({})
        noticias = list(cursor)
        
        total_noticias = len(noticias)
        print(f"Foram encontradas {total_noticias} noticias no banco.")
        
        if total_noticias == 0:
            print("Nenhum dado para exportar.")
            return

        print(f"Gerando arquivo JSON ('{output_file}')...")
        
        # Converter ObjectIds para string
        for noticia in noticias:
            if '_id' in noticia:
                noticia['_id'] = str(noticia['_id'])
                
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(noticias, f, indent=4, ensure_ascii=False)
            
        print(f"\n[SUCESSO] Todos os dados foram exportados com sucesso para o arquivo: '{output_file}'!")
        
    except Exception as e:
        print(f"\n[ERRO] Ocorreu uma falha durante a exportacao: {e}")

if __name__ == "__main__":
    export_db_to_json()
