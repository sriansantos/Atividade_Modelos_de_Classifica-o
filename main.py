import os
from database import NewsDatabase
import model

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def main():
    db = NewsDatabase()

    print("=== IA DE SENTIMENTOS - APS ===")

    if not db.connect():
        print("\n[ERRO CRITICO] Falha ao conectar no MongoDB.")
        return

    while True:
        print("\n=== MENU PRINCIPAL ===")
        print("1. Coletar noticias da internet (insercao automatica em massa)")
        print("2. Treinar IA com os dados do banco")
        print("3. Testar com noticia MANUAL")
        print("4. Comparar Algoritmos (Benchmark)")
        print("5. Ver estatisticas do banco (Positivas x Negativas)")
        print("6. Limpar SENTIMENTOS das noticias (mantem as noticias)")
        print("7. Limpar banco de dados COMPLETO")
        print("8. Sair")

        choice = input("\nEscolha uma opcao: ")

        # ============================================================
        # Opcao 1: Coleta automatica em massa da internet
        # ============================================================
        if choice == '1':
            from coletar import buscar_todas_noticias

            print("\n=== COLETA DE NOTICIAS AUTOMATICA EM MASSA ===")
            print("Buscando noticias da internet (isso pode levar alguns minutos)...")
            noticias_brutas = buscar_todas_noticias()
            print(f"\nEncontradas {len(noticias_brutas)} noticias unicas nas buscas.")
            print("Inserindo as noticias diretamente no banco de dados...")
            
            salvas = 0
            duplicadas = 0

            for noticia in noticias_brutas:
                # Verifica se a noticia ja existe pelo titulo para evitar duplicatas
                existe = db.collection.find_one({"titulo": noticia['titulo']})
                if not existe:
                    db.collection.insert_one(noticia)
                    salvas += 1
                else:
                    duplicadas += 1

            print(f"\n=== FIM DA COLETA E INSERCAO ===")
            print(f"Noticias novas salvas no banco : {salvas}")
            print(f"Noticias duplicadas ignoradas  : {duplicadas}")
            input("\nPressione Enter para voltar ao menu...")

        # ============================================================
        # Opcao 2: Treinar IA
        # ============================================================
        elif choice == '2':
            print("\n=== ESCOLHA O ALGORITMO PARA TREINAR ===")
            print("1.  GaussianNB          (Bayes Ingenuo - rapido)")
            print("2.  MLP (Rede Neural)   (3 camadas: 128 -> 64 -> 32 neuronios)")
            print("3.  Decision Tree       (Arvore de Decisao)")
            print("4.  KNN                 (K-Vizinhos mais proximos)")
            print("5.  Reg. Logistica      (Regressao Logistica - rapido)")
            print("6.  LDA                 (Analise Discriminante Linear)")
            print("7.  SVM                 (Maquina de Vetores de Suporte)")
            print("8.  Random Forest       (Floresta Aleatoria - recomendado)")
            print("9.  AdaBoost            (Conjunto de classificadores fracos)")
            print("10. QDA                 (Analise Discriminante Quadratica)")
            algo_choice = input("\nSua escolha (1-10): ").strip()

            algo_map = {
                "1":  "GaussianNB",
                "2":  "MLP",
                "3":  "DecisionTree",
                "4":  "KNN",
                "5":  "LogisticRegression",
                "6":  "LDA",
                "7":  "SVM",
                "8":  "RandomForest",
                "9":  "AdaBoost",
                "10": "QDA",
            }
            algoritmo = algo_map.get(algo_choice, "MLP")
            print(f"\n[...] Treinando com: {algoritmo}")

            if model.treinar(db, algoritmo):
                print("\n[SUCESSO] IA treinada!")
            else:
                print("\n[ERRO] Falha no treinamento.")
            input("\nPressione Enter para voltar...")


        # ============================================================
        # Opcao 3: Teste manual
        # ============================================================
        elif choice == '3':
            clear_screen()
            print("=" * 50)
            print("   TESTE MANUAL - ANALISE DE SENTIMENTO DA IA")
            print("=" * 50)

            if not model.treinado:
                print("\n[AVISO] A IA nao foi treinada ainda.")
                print("        O resultado sera baseado em um lexico de palavras-chave,")
                print("        nao em um modelo treinado com os dados do banco.\n")
            else:
                print(f"\n  Algoritmo ativo : {model.algoritmo_nome}")
                print(f"  Acuracia treino : {model.acuracia_treino_global:.2%}")
                print(f"  Acuracia teste  : {model.acuracia_teste_global:.2%}")
                print("-" * 50)

            while True:
                texto_prof = input("\nDigite a noticia para analisar (ou 'sair' para voltar):\n> ").strip()

                if texto_prof.lower() == 'sair' or not texto_prof:
                    break

                pred, prob_pos, prob_neg = model.prever(texto_prof)

                print("\n" + "=" * 50)
                if model.treinado:
                    # Barra visual de probabilidade
                    barra_pos = int(prob_pos * 30)
                    barra_neg = int(prob_neg * 30)
                    print(f"  CLASSIFICACAO   : {'✔ POSITIVO' if pred == 'Positivo' else '✘ NEGATIVO'}")
                    print(f"\n  Probabilidade por classe:")
                    print(f"    Positivo [{('█' * barra_pos).ljust(30)}] {prob_pos:.1%}")
                    print(f"    Negativo [{('█' * barra_neg).ljust(30)}] {prob_neg:.1%}")
                    print(f"\n  Nota: A probabilidade acima e a certeza do modelo")
                    print(f"        PARA ESTA NOTICIA especifica, nao a acuracia geral.")
                else:
                    print(f"  CLASSIFICACAO (Lexico): {pred}")
                    print(f"  (IA nao treinada - baseado apenas em palavras-chave)")
                print("=" * 50)


        # ============================================================
        # Opcao 4: Benchmark
        # ============================================================
        elif choice == '4':
            print("\n=== COMPARATIVO DE ALGORITMOS (BENCHMARK) ===")
            resultados, erro = model.comparar_modelos(db)
            if erro:
                print(erro)
            else:
                print("\n=== RESULTADOS (TREINO 70% / TESTE 30%) ===")
                for nome_modelo, acuracia in resultados.items():
                    print(f"-> {nome_modelo}: {acuracia:.2%}")
            input("\nPressione Enter para voltar...")

        # ============================================================
        # Opcao 5: Estatisticas do banco
        # ============================================================
        elif choice == '5':
            print("\n=== ESTATISTICAS DO BANCO ===")
            total     = db.collection.count_documents({})
            positivas = db.collection.count_documents({"sentiment": "Positivo"})
            negativas = db.collection.count_documents({"sentiment": "Negativo"})
            sem_label = db.collection.count_documents({"sentiment": {"$exists": False}})
            print(f"Total de noticias no banco : {total}")
            print(f"  -> Positivas             : {positivas}")
            print(f"  -> Negativas             : {negativas}")
            print(f"  -> Sem classificacao     : {sem_label}")
            input("\nPressione Enter para voltar...")

        # ============================================================
        # Opcao 6: Limpar apenas os sentimentos (mantem as noticias)
        # ============================================================
        elif choice == '6':
            print("\n=== LIMPAR SENTIMENTOS ===")
            print("Isso remove apenas o campo 'sentiment' das noticias.")
            print("As noticias continuam no banco, mas precisarao ser reclassificadas.")
            resp = input("Tem certeza? Digite 'SIM' para confirmar: ")
            if resp.strip() == 'SIM':
                resultado = db.collection.update_many(
                    {"sentiment": {"$exists": True}},
                    {"$unset": {"sentiment": ""}}
                )
                model.treinado = False
                print(f"\n[OK] Sentimentos removidos de {resultado.modified_count} noticias.")
            else:
                print("Operacao cancelada.")
            input("\nPressione Enter para voltar...")

        # ============================================================
        # Opcao 7: Limpar banco completo
        # ============================================================
        elif choice == '7':
            print("\n=== LIMPAR BANCO DE DADOS COMPLETO ===")
            print("ATENCAO: Isso apaga TODAS as noticias do banco (incluindo sentimentos).")
            resp = input("Tem certeza? Digite 'SIM' para confirmar: ")
            if resp.strip() == 'SIM':
                resultado = db.collection.delete_many({})
                model.treinado = False
                print(f"\n[OK] {resultado.deleted_count} documentos removidos.")
            else:
                print("Operacao cancelada.")
            input("\nPressione Enter para voltar...")

        elif choice == '8':
            print("Saindo...")
            break

if __name__ == "__main__":
    main()
