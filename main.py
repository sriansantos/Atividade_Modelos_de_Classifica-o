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
        print("1. Coletar noticias da internet (revisao manual uma a uma)")
        print("2. Treinar IA com os dados do banco")
        print("3. Testar com noticia MANUAL")
        print("4. Comparar Algoritmos (Benchmark)")
        print("5. Limpar banco de dados")
        print("6. Sair")

        choice = input("\nEscolha uma opcao: ")

        # ============================================================
        # Opcao 1: Coleta da internet com revisao manual um a um
        # ============================================================
        if choice == '1':
            from coletar import buscar_todas_noticias

            print("\n=== COLETA DE NOTICIAS COM REVISAO MANUAL ===")
            print("Buscando noticias da internet...")
            noticias_brutas = buscar_todas_noticias()
            print(f"\nEncontradas {len(noticias_brutas)} noticias unicas.")
            print("Agora voce vai revisar cada uma. Decida se ela entra no banco e valide o sentimento.\n")
            input("Pressione Enter para comecar a revisao...")

            salvas = 0
            puladas = 0

            for i, noticia in enumerate(noticias_brutas):
                clear_screen()

                titulo = noticia.get('titulo', '')
                corpo  = noticia.get('corpo', titulo)

                print(f"[{i+1}/{len(noticias_brutas)}] | Salvas: {salvas} | Puladas: {puladas}")
                print("=" * 60)
                print(f"TITULO : {titulo}")
                print(f"CONTEUDO: {corpo[:400]}")
                print("=" * 60)

                # IA prediz o sentimento
                pred, conf = model.prever(corpo)
                if model.treinado:
                    print(f"\nPALPITE DA IA  : >> {pred} << (Confianca: {conf:.1%})")
                else:
                    print(f"\nPALPITE DA IA  : >> {pred} << (Baseado em palavras-chave, IA nao treinada)")

                print("\nO que voce quer fazer com esta noticia?")
                print("  1. Salvar como POSITIVO")
                print("  2. Salvar como NEGATIVO")
                print("  3. Pular (nao salvar)")
                print("  0. Parar a coleta agora")

                resp = input("\nSua escolha: ").strip()

                if resp == '1':
                    noticia['sentiment'] = 'Positivo'
                    db.collection.insert_one(noticia)
                    salvas += 1
                    print("[OK] Salva como POSITIVO!")

                elif resp == '2':
                    noticia['sentiment'] = 'Negativo'
                    db.collection.insert_one(noticia)
                    salvas += 1
                    print("[OK] Salva como NEGATIVO!")

                elif resp == '3':
                    puladas += 1
                    print("[PULADA]")

                elif resp == '0':
                    print("Coleta interrompida pelo usuario.")
                    break

                else:
                    puladas += 1
                    print("[Entrada invalida, noticia pulada]")

            print(f"\n=== FIM DA COLETA ===")
            print(f"Noticias salvas no banco: {salvas}")
            print(f"Noticias puladas        : {puladas}")
            input("\nPressione Enter para voltar ao menu...")

        # ============================================================
        # Opcao 2: Treinar IA
        # ============================================================
        elif choice == '2':
            print("\n=== ESCOLHA O ALGORITMO ===")
            print("1. Regressao Logistica (Mais rapido)")
            print("2. Rede Neural MLP (3 camadas: 128 -> 64 -> 32 neuronios)")
            print("3. Random Forest (Arvores de Decisao)")
            algo_choice = input("Sua escolha: ")

            algo_map = {"1": "LogisticRegression", "2": "MLP", "3": "RandomForest"}
            algoritmo = algo_map.get(algo_choice, "MLP")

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
            print("=== TESTE MANUAL PARA O PROFESSOR ===")
            if not model.treinado:
                print("\n[AVISO] IA nao treinada. Resultado baseado em palavras-chave.\n")
            texto_prof = input("\nDigite a noticia para a IA analisar:\n> ")
            if texto_prof:
                pred, conf = model.prever(texto_prof)
                print("\n" + "="*30)
                if model.treinado:
                    print(f"RESULTADO  : {pred}")
                    print(f"CONFIANCA  : {conf:.2%}")
                else:
                    print(f"RESULTADO (Lexico): {pred}")
                print("="*30)
            input("\nPressione Enter para voltar...")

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
        # Opcao 5: Limpar banco
        # ============================================================
        elif choice == '5':
            print("\n=== LIMPAR BANCO DE DADOS ===")
            print("ATENCAO: Isso apaga TODAS as noticias do banco (incluindo sentimentos).")
            resp = input("Tem certeza? Digite 'SIM' para confirmar: ")
            if resp.strip() == 'SIM':
                resultado = db.collection.delete_many({})
                model.treinado = False
                print(f"\n[OK] {resultado.deleted_count} documentos removidos.")
            else:
                print("Operacao cancelada.")
            input("\nPressione Enter para voltar...")

        elif choice == '6':
            print("Saindo...")
            break

if __name__ == "__main__":
    main()
