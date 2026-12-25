# Assistant multi-agents de service client e-commerce

Un client demande où est sa commande ou veut être remboursé. Un agent orchestrateur comprend la demande et la confie à un agent spécialisé, qui consulte la boutique avec des droits limités à ce client.

**Le modèle peut préparer un remboursement, jamais le payer.** Le paiement demande un clic du client et, au-delà d'un plafond, l'accord du support. Cette règle est appliquée par le serveur, pas par le prompt.

Technologies : Python, Claude sur Amazon Bedrock, MCP (Model Context Protocol), A2A (Agent2Agent), FastAPI, SQLite, Docker.

![Page de démo : le remboursement préparé attend la confirmation du client](docs/demo.png)

## Architecture

```mermaid
flowchart LR
    U[Client ou support] -->|chat| O[Orchestrateur<br/>Claude]
    U -->|clic : confirmer, approuver| S[API du site<br/>sans modèle]
    O -->|A2A| C[Agent commandes<br/>Claude]
    O -->|A2A| R[Agent remboursements<br/>Claude]
    C -->|MCP| M[Serveur MCP<br/>droits, règles, audit]
    R -->|MCP| M
    S -->|MCP| M
    M --> D[(SQLite)]
```

L'API du site et l'orchestrateur sont dans le même service, mais suivent deux chemins séparés avec des jetons différents.

| Service | Port | Rôle |
|---|---|---|
| `orchestrator` | 8000 | API publique, page web de démo, dialogue avec l'utilisateur |
| `orders-agent` | 8001 | Consultation des commandes, en lecture seule |
| `refunds-agent` | 8002 | Éligibilité et préparation des remboursements |
| `shop-mcp` | 8100 | Seul accès aux données : vérifie les droits et applique les règles |

## Démarrage

Le mode `stub`, actif par défaut dans `.env.example`, remplace Claude par des règles fixes. Il permet de lancer tout le projet sans compte AWS, mais ne montre pas la qualité des réponses.

```bash
cp .env.example .env
python3 -c "import secrets; print(secrets.token_urlsafe(48))"   # à copier dans JWT_SECRET
docker compose up --build
```

Ouvrir ensuite <http://127.0.0.1:8000>.

Sans Docker (Python 3.10 ou plus récent) :

```bash
python3 -m venv .venv && . .venv/bin/activate   # Debian/Ubuntu : paquet python3-venv requis
pip install -e ".[dev]"
shop-assistant all
```

### Scénario de démo

1. En tant qu'Alice : « Où est ma commande ORD-1002 ? »
2. « Je veux un remboursement de ORD-1001, le casque est cassé. » Un bouton de confirmation apparaît. Rien n'est payé avant le clic.
3. « Remboursement de ORD-1004, l'écran a des pixels morts. » Après confirmation, le montant dépasse 100 € : la demande passe au support.
4. En tant que Sam (support) : approuver ou refuser la demande.
5. En tant que Bob : demander la commande ORD-1001 d'Alice. Elle reste introuvable.

`shop-assistant audit` affiche ensuite qui a fait quoi, par quel agent, et ce qui a été refusé. Avec Docker : `docker compose exec shop-mcp shop-assistant audit`.

### Utiliser Claude sur Bedrock

1. Demander l'accès au modèle dans la console Amazon Bedrock.
2. Autoriser `bedrock:InvokeModel` sur le modèle et son profil d'inférence.
3. Fournir des identifiants AWS (profil, variables d'environnement ou rôle IAM). Avec Docker Compose, les exporter dans le terminal.
4. Mettre `LLM_PROVIDER=bedrock` dans `.env`.

| Besoin | `BEDROCK_MODEL_ID` |
|---|---|
| Par défaut | `global.anthropic.claude-opus-5-6` |
| Traitement dans l'UE | `eu.anthropic.claude-opus-5-5`, avec `BEDROCK_FALLBACK_MODEL_ID` vide |

Claude Opus 5.6 exige une rétention des données de 30 jours sur le compte AWS et n'a pas de profil d'inférence européen. Si un filtre de sécurité du modèle refuse une demande, le SDK réessaie avec le modèle de `BEDROCK_FALLBACK_MODEL_ID`.

## Gestion des accès

Chaque appel entre services porte un nouveau jeton JWT qui contient l'utilisateur, le service destinataire, la chaîne des agents intermédiaires et les droits.

- **Les droits ne font que diminuer.** Un agent reçoit l'intersection des droits de l'utilisateur et de ceux prévus pour l'agent.
- **Un jeton ne sert qu'à un service.** Celui du navigateur est refusé par les agents et par le serveur MCP.
- **L'identité vient du jeton**, jamais d'un argument choisi par le modèle.

| Droit | Client | Support | Agent commandes | Agent remboursements |
|---|:-:|:-:|:-:|:-:|
| Lire ses commandes | ✓ | ✓ | ✓ | ✓ |
| Lire toutes les commandes | | ✓ | si support | si support |
| Préparer un remboursement | ✓ | | | si client |
| Confirmer son remboursement | ✓ | | | |
| Approuver un remboursement | | ✓ | | |

## Contrôle des actions

| Risque | Protection |
|---|---|
| Le modèle est manipulé, par exemple par une note de commande piégée | Aucun agent n'a le droit de payer. Le serveur refuse aussi toute confirmation passée par un agent |
| Montant inventé | Le montant est calculé par le serveur à partir de la commande |
| Double remboursement | Transaction et index unique en base |
| Remboursement découpé pour éviter l'accord du support | Le plafond porte sur le total des 30 derniers jours |
| Confirmation oubliée | La demande expire après 30 minutes |
| Recherche de commandes d'autres clients | Même réponse que la commande existe ou non |
| Action contestée | Journal d'audit des succès et des refus |

Le plafond, le délai de remboursement et la durée de confirmation se règlent dans `.env`.

## Tests

```bash
pytest
```

Les tests lancent les quatre services sur de vrais ports HTTP et ne remplacent que l'appel à Bedrock. L'un d'eux simule un modèle hostile qui tente de payer un remboursement et de lire la commande d'un autre client. Ils vérifient les règles et les échanges entre services, pas la qualité des réponses de Claude.

## Limites avant une mise en production

- **Paiement simulé** : le statut passe à `refunded`, aucun prestataire n'est appelé.
- **Connexion de démo sans mot de passe** (`DEMO_LOGIN`) : à remplacer par un vrai fournisseur d'identité, comme Amazon Cognito.
- **Secret JWT partagé** : un service compromis pourrait créer des jetons. Il faudrait un service d'émission dédié et des clés asymétriques.
- **Conversations en mémoire** : elles disparaissent au redémarrage et imposent une seule instance de l'orchestrateur.
- **SQLite et HTTP interne** : prévoir une base gérée, TLS entre services et une limite de débit par utilisateur.

## Organisation du code

```text
src/shop_assistant/
├── auth.py            jetons, rôles, délégation
├── llm.py             client Bedrock et boucle d'outils commune
├── stub_llm.py        modèle factice hors ligne
├── mcp_client.py      appels au serveur MCP
├── mcp_server/        outils MCP, règles métier, audit
├── agents/            agents spécialisés exposés en A2A
└── orchestrator/      API, délégation A2A, page web
```

## Licence

[MIT](LICENSE)
