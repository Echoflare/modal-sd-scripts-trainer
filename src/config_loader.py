import json
from pathlib import Path


class ConfigLoader:
    def __init__(self, config_dir="config", mappings_dir="mappings"):
        self.config_dir = Path(config_dir)
        if not self.config_dir.exists() and Path("/root/config").exists():
            self.config_dir = Path("/root/config")
        self.mappings_dir = Path(mappings_dir)
        if not self.mappings_dir.exists() and Path("/root/mappings").exists():
            self.mappings_dir = Path("/root/mappings")
        self._cache = {}

    def _load_file(self, path):
        path = Path(path)
        if path in self._cache:
            return self._cache[path]
        if not path.exists():
            self._cache[path] = {}
            return self._cache[path]
        try:
            with open(path, "r", encoding="utf-8") as f:
                self._cache[path] = json.load(f)
        except Exception as e:
            print(f"Error loading {path}: {e}")
            self._cache[path] = {}
        return self._cache[path]

    def _load(self, filename):
        return self._load_file(self.config_dir / filename)

    def _load_mapping(self, filename):
        return self._load_file(self.mappings_dir / filename)

    @property
    def app_config(self):
        return self._load("app.json")

    @property
    def trainer_config(self):
        return self._load("trainer.json")

    @property
    def models_config(self):
        return self._load("models.json")

    @property
    def dataset_config(self):
        return self._load("dataset.json")

    @property
    def training_config(self):
        return self._load("training.json")

    @property
    def files_config(self):
        return self._load("files.json")

    @property
    def tokens_config(self):
        return self._load("tokens.json")

    @property
    def hub_config(self):
        return self._load("hub.json")

    @property
    def tagger_config(self):
        return self._load("tagger.json")

    @property
    def tagger_models_config(self):
        return self._load_mapping("tagger_models.json")

    @property
    def trainer_mappings(self):
        return self._load_mapping("trainer.json")
