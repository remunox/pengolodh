# Pengolodh

Середовище для письменника: розділи книги й нотатки лору в одному місці, а агент на запит перевіряє фрагмент тексту на узгодженість із лором і попередніми розділами та пропонує виправлення. Повністю локально й повністю на Ruby, включно з навчанням моделей.

План і рішення — у [`PLAN.md`](./PLAN.md).

## Вимоги

- Ruby 3.4 через [mise](https://mise.jdx.dev) (`mise.toml`)
- [LM Studio](https://lmstudio.ai) з увімкненим сервером на `localhost:1234`:
  - чат-модель із підтримкою tool calling (для розробки — `mistralai/ministral-3-3b`)
  - модель ембеддингів `text-embedding-nomic-embed-text-v1.5`
- PostgreSQL з розширенням [pgvector](https://github.com/pgvector/pgvector) (векторний пошук)
- Для навчання моделей: LibTorch 2.15 (CPU) у `vendor/libtorch` — див. нижче

## Встановлення

```sh
mise install
bundle install
```

### PostgreSQL і pgvector (Arch)

```sh
sudo pacman -S postgresql pgvector
sudo -iu postgres initdb -D /var/lib/postgres/data
sudo systemctl enable --now postgresql
sudo -iu postgres createuser -s "$USER"
createdb pengolodh_development
psql -d pengolodh_development -c "CREATE EXTENSION IF NOT EXISTS vector"
```

### LibTorch для `torch-rb`

`torch-rb` 0.27 потребує LibTorch 2.15.x. CPU-збірка розпаковується в `vendor/` (не потрапляє в git):

```sh
mkdir -p vendor && cd vendor
curl -L -o libtorch.zip "https://download-r2.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-2.15.0%2Bcpu.zip"
unzip -q libtorch.zip && rm libtorch.zip
cd ..
bundle config set --local build.torch-rb --with-torch-dir="$PWD/vendor/libtorch"
```

## Тексти

Тексти книг (`data/`), згенеровані навчальні дані (`datasets/`) і ваги моделей (`models/`) зберігаються лише локально: твори Толкіна захищені авторським правом.
