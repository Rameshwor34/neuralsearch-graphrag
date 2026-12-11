"""Build a small, realistic product catalogue when ShopAssist's data is absent.

ShopAssist AI keeps its catalogue in Chroma. If that data is not available on
this machine, we generate a deterministic sample with the same shape (id, name,
category, brand, description, price, stock) so the adapter and the before/after
measurement still run end to end. ``docs/ASSUMPTIONS.md`` records that this
sample was used, and the write-up repeats it.

    python integrations/shopassist/make_catalog.py --products 240
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

TEMPLATES = {
    "laptop": (
        ["Aero", "Vector", "Northwind", "Quanta"],
        ["14-inch ultrabook", "16-inch creator laptop", "gaming laptop", "2-in-1 convertible"],
        ["16 GB RAM, 512 GB SSD", "32 GB RAM, 1 TB SSD", "RTX graphics, 165 Hz display"],
        (799, 1899),
    ),
    "headphones": (
        ["Auralis", "ToneBox", "Northwind Audio", "Sonic"],
        ["wireless over-ear headphones", "noise cancelling earbuds", "studio monitors"],
        ["40 h battery, USB-C", "hybrid ANC, Bluetooth 5.3"],
        (49, 349),
    ),
    "coffee_maker": (
        ["Brewline", "CupCraft", "Morning Co"],
        ["drip coffee maker", "espresso machine", "pour-over kettle"],
        ["12-cup glass carafe", "15-bar pressure pump", "stainless steel, 1 L"],
        (29, 499),
    ),
    "backpack": (
        ["Trailhead", "CarryAll", "Northwind Gear"],
        ["commuter backpack", "hiking daypack", "travel carry-on backpack"],
        ["fits 15-inch laptop, water resistant", "35 L, rain cover included"],
        (39, 189),
    ),
    "monitor": (
        ["Clearview", "PixelPeak", "Quanta"],
        ["27-inch 4K monitor", "34-inch ultrawide monitor", "portable USB-C monitor"],
        ["IPS, 99% sRGB, Height adjustable", "144 Hz, 1 ms response"],
        (199, 899),
    ),
    "keyboard": (
        ["KeyForge", "Tactile", "Quanta"],
        ["mechanical keyboard", "low-profile wireless keyboard", "split ergonomic keyboard"],
        ["hot-swappable switches, RGB", "USB-C, 3 device pairing"],
        (59, 229),
    ),
}

ADJECTIVES = ["compact", "premium", "budget", "rugged", "silent", "lightweight"]


def build(count: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    products: list[dict] = []
    categories = list(TEMPLATES)
    while len(products) < count:
        category = rng.choice(categories)
        brands, kinds, specs, (low, high) = TEMPLATES[category]
        brand = rng.choice(brands)
        adjective = rng.choice(ADJECTIVES)
        kind = rng.choice(kinds)
        spec = rng.choice(specs)
        price = round(rng.uniform(low, high), 2)
        stock = rng.choice([0, 3, 12, 40, 120])
        shipping = rng.choice(
            ["Ships in 2 days.", "Free returns in 30 days.", "Extended warranty available."]
        )
        products.append(
            {
                "id": f"SKU-{len(products) + 1:04d}",
                "name": f"{brand} {adjective.capitalize()} {kind.title()}",
                "category": category,
                "brand": brand,
                "description": f"{spec}. {shipping}",
                "price": price,
                "stock": stock,
            }
        )
    return products


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, default=240)
    parser.add_argument("--out", default="data/shopassist/products.json")
    args = parser.parse_args()

    products = build(args.products)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(products, indent=2), encoding="utf-8")
    print(f"wrote {len(products)} products to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
