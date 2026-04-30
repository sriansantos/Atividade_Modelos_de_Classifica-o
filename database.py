import json
import ssl
from pymongo import MongoClient
import os
import certifi
from dotenv import load_dotenv

# Carrega variáveis de ambiente
load_dotenv()

class NewsDatabase:
    def __init__(self):
        self.uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
        self.db_name = os.getenv("DB_NAME", "aps_sentimentos")
        self.collection_name = os.getenv("COLLECTION_NAME", "noticias")
        self.local_file = "noticias_local.json"

        self.client = None
        self.db = None
        self.collection = None
        self.local_mode = False

    def connect(self):
        """Tenta conectar ao MongoDB Atlas com 3 estratégias SSL diferentes."""

        # Contexto SSL personalizado — desativa verificação total
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        tentativas = [
            ("certifi",                  {"tlsCAFile": certifi.where()}),
            ("tlsAllowInvalid",          {"tlsAllowInvalidCertificates": True}),
            ("tlsInsecure",              {"tlsInsecure": True}),
        ]

        for nome, opcoes in tentativas:
            try:
                self.client = MongoClient(
                    self.uri,
                    serverSelectionTimeoutMS=8000,
                    **opcoes
                )
                self.client.server_info()
                self.db = self.client[self.db_name]
                self.collection = self.db[self.collection_name]
                print(f"Conectado ao MongoDB Atlas ({self.db_name})! [SSL: {nome}]")
                self.local_mode = False
                return True
            except Exception as e:
                ultimo_erro = e
                continue

        print(f"\n[ERRO CRITICO] Falha ao conectar no Atlas: {ultimo_erro}")
        print("Verifique sua conexao com a internet e as configuracoes do MongoDB Atlas.")
        return False

    def _create_initial_json(self):
        sample_news = [
            {"_id": 1, "titulo": "Enchente em Goiás", "corpo": "As fortes chuvas causaram enchentes em diversas cidades de Goiás hoje."},
            {"_id": 2, "titulo": "Reflorestamento no Cerrado", "corpo": "Projeto de reflorestamento recupera 100 hectares de mata nativa no Cerrado."},
            {"_id": 3, "titulo": "Queimadas recordes", "corpo": "O número de queimadas no Centro-Oeste bateu recorde este mês devido à seca."},
        ]
        with open(self.local_file, 'w', encoding='utf-8') as f:
            json.dump(sample_news, f, indent=4, ensure_ascii=False)

    def _read_local(self):
        with open(self.local_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _write_local(self, data):
        with open(self.local_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def get_unlabeled_news(self, limit=10):
        if not self.local_mode:
            # Prioriza notícias que não têm o campo 'sentiment'
            return list(self.collection.find({"sentiment": {"$exists": False}}).limit(limit))
        
        data = self._read_local()
        unlabeled = [n for n in data if "sentiment" not in n]
        return unlabeled[:limit]

    def update_sentiment(self, news_id, sentiment):
        if not self.local_mode:
            self.collection.update_one({"_id": news_id}, {"$set": {"sentiment": sentiment}})
            return

        data = self._read_local()
        for n in data:
            if n.get('_id') == news_id:
                n['sentiment'] = sentiment
        self._write_local(data)

    def get_training_data(self):
        if not self.local_mode:
            cursor = self.collection.find({"sentiment": {"$exists": True}})
            texts, labels = [], []
            for doc in cursor:
                # Usa o campo 'corpo' como fonte principal, conforme o script de coleta
                text = doc.get('corpo') or doc.get('content') or doc.get('text') or doc.get('titulo')
                if text:
                    texts.append(text)
                    labels.append(doc['sentiment'])
            return texts, labels

        data = self._read_local()
        texts, labels = [], []
        for n in data:
            if "sentiment" in n:
                text = n.get('corpo') or n.get('content') or n.get('text') or n.get('titulo')
                texts.append(text)
                labels.append(n['sentiment'])
        return texts, labels

    def clear_all_sentiments(self):
        """Remove o campo 'sentiment' de TODAS as notícias, reiniciando a classificação."""
        if not self.local_mode:
            result = self.collection.update_many(
                {"sentiment": {"$exists": True}},
                {"$unset": {"sentiment": ""}}
            )
            return result.modified_count
        
        data = self._read_local()
        count = 0
        for n in data:
            if "sentiment" in n:
                del n["sentiment"]
                count += 1
        self._write_local(data)
        return count
