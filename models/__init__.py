from .mlp import MLP


def build_model(name: str, num_classes: int = 10):
    key = name.upper()
    if key == "MLP":
        return MLP(num_classes=num_classes)
    raise ValueError(f"Unsupported model: {name}")
