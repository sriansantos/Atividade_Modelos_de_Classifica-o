import os
import sys
from database import NewsDatabase
from model import SentimentAnalyzer
from base_data import BASE_TRAINING_DATA

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    db = NewsDatabase()
    ai = SentimentAnalyzer()
    
    print("=== IA DE SENTIMENTOS - APS ===")
    
    # 1. Tentar conectar
    if not db.connect():
        # Este bloco agora so e acessado se falhar ate o modo simulacao
        print("\n[ERRO CRITICO] Falha total no sistema de dados.")
        return
    
    # 2. Carregar modelo existente se houver
    if ai.load_model():
        print("Modelo de IA carregado e pronto!")
    else:
        print("Iniciando com Palpites Simples (Cold Start).")

    while True:
        # Nota: clear_screen() limpa tudo, verifique se seu terminal suporta
        print("\n=== MENU PRINCIPAL ===")
        print("1. Classificar Noticias (Melhorar IA)")
        print("2. Re-treinar IA agora")
        print("3. Testar com noticia MANUAL (Para o Professor)")
        print("4. Sair")
        
        choice = input("\nEscolha uma opcao: ")
        
        if choice == '1':
            noticias = db.get_unlabeled_news(limit=5)
            if not noticias:
                print("\nNao ha noticias sem classificacao no banco de dados!")
                input("\nPressione Enter para voltar...")
                continue
            
            for doc in noticias:
                clear_screen()
                titulo = doc.get('titulo', 'Sem Titulo')
                conteudo = doc.get('corpo') or doc.get('content') or doc.get('text') or "Sem conteudo"
                
                print(f"--- NOTICIA ---")
                print(f"TITULO: {titulo}")
                print(f"CONTEUDO: {conteudo[:300]}...")
                print(f"----------------")
                
                pred, conf = ai.predict(conteudo)
                if ai.is_trained:
                    print(f"\nPALPITE DA IA: >> {pred} << (Confianca: {conf:.1%})")
                else:
                    print(f"\nPALPITE DA IA: >> {pred} << (Baseado em palavras-chave)")
                
                print("\nQual o sentimento real?")
                print("1. Positivo | 2. Negativo | 3. Neutro | 4. Pular")
                resp = input("Sua resposta: ")
                
                sentimento_map = {"1": "Positivo", "2": "Negativo", "3": "Neutro"}
                news_id = doc.get('_id') or doc.get('id')
                
                if resp in sentimento_map:
                    sent_real = sentimento_map[resp]
                    db.update_sentiment(news_id, sent_real)
                    print(f"Salvo como {sent_real}!")
                elif resp == "4":
                    continue
                
                input("\nProxima noticia... (Enter)")

        elif choice == '2':
            print("\nBuscando dados para treinamento...")
            db_texts, db_labels = db.get_training_data()
            
            # Une os dados do Banco com os Exemplos Mestres (Base Data)
            base_texts = [d[0] for d in BASE_TRAINING_DATA]
            base_labels = [d[1] for d in BASE_TRAINING_DATA]
            
            final_texts = base_texts + db_texts
            final_labels = base_labels + db_labels
            
            print(f"Treinando com {len(db_texts)} noticias do banco + {len(base_texts)} exemplos mestres.")
            
            if len(final_texts) < 2:
                print("Erro: Sem dados suficientes para treinar.")
            else:
                if ai.train(final_texts, final_labels):
                    print("IA Treinada com sucesso (Conhecimento Unificado)!")
                else:
                    print("Falha no treinamento.")
            input("\nPressione Enter para voltar...")

        elif choice == '3':
            clear_screen()
            print("=== TESTE MANUAL PARA O PROFESSOR ===")
            texto_prof = input("\nDigite a noticia para a IA analisar:\n> ")
            if texto_prof:
                pred, conf = ai.predict(texto_prof)
                print("\n" + "="*30)
                if ai.is_trained:
                    print(f"RESULTADO: {pred}")
                    print(f"CONFIANCA: {conf:.2%}")
                else:
                    print(f"RESULTADO (Lexico): {pred}")
                print("="*30)
            input("\nPressione Enter para voltar...")

        elif choice == '4':
            print("Saindo...")
            break

if __name__ == "__main__":
    main()
