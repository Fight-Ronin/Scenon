"""JSON shared by scene manifests, design files and model responses."""
import json


def parse(text):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("Duplicate JSON fields")
        return data
    return json.loads(text, object_pairs_hook=unique)


def read(path):
    return parse(path.read_text(encoding="utf-8"))


def write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
