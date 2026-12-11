"""Prepare a clean, deduplicated dataset of realistic e-commerce search queries."""

import argparse
import csv
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import yaml


# Domain-grouped products & brands so queries stay realistic and coherent
DOMAINS: Dict[str, Dict[str, List[str]]] = {
    "audio": {
        "products": [
            "sony wh-1000xm5",
            "bose quietcomfort ultra",
            "airpods pro 2",
            "sony wf-1000xm5",
            "sennheiser momentum 4",
            "jbl flip 6",
            "sonos era 100",
        ],
        "categories": [
            "noise cancelling headphones",
            "wireless earbuds",
            "bluetooth speaker",
            "over ear headphones",
            "soundbar",
        ],
        "brands": ["sony", "bose", "apple", "jbl", "sennheiser", "sonos"],
    },
    "footwear_apparel": {
        "products": [
            "nike air zoom pegasus",
            "adidas ultraboost",
            "asics gel kayano",
            "brooks ghost 16",
            "north face borealis backpack",
            "patagonia nano puff jacket",
            "levi 501 jeans",
            "lululemon align leggings",
            "salomon speedcross 6",
        ],
        "categories": [
            "running shoes",
            "trail running shoes",
            "walking shoes",
            "waterproof hiking boots",
            "winter parka",
            "laptop backpack",
            "carry on luggage",
        ],
        "brands": ["nike", "adidas", "asics", "new balance", "patagonia", "north face", "lululemon", "levis"],
    },
    "computing_mobile": {
        "products": [
            "iphone 16 pro",
            "samsung galaxy s24",
            "google pixel 9",
            "macbook air m3",
            "dell xps 13",
            "ipad air",
            "kindle paperwhite",
            "logitech mx master 3s",
            "keychron q1 mechanical keyboard",
            "anker magsafe power bank",
            "samsung t7 portable ssd",
            "lg c4 oled tv",
            "samsung qn90d qled tv",
            "canon eos r50",
            "playstation 5 slim",
            "nintendo switch oled",
        ],
        "categories": [
            "4k smart tv",
            "gaming laptop",
            "mechanical keyboard",
            "usb c monitor",
            "gaming monitor",
            "wireless mouse",
            "portable ssd",
            "mirrorless camera",
        ],
        "brands": ["apple", "samsung", "google", "dell", "lg", "logitech", "anker", "asus", "sony", "canon"],
    },
    "home_kitchen": {
        "products": [
            "dyson v15 detect vacuum",
            "roborock s8 robot vacuum",
            "ninja dualzone air fryer",
            "breville barista express",
            "keurig k-elite coffee maker",
            "kitchenaid stand mixer",
            "instant pot duo",
            "yeti rambler tumbler",
            "hydro flask 32oz bottle",
            "herman miller aeron chair",
            "steelcase leap chair",
        ],
        "categories": [
            "espresso machine",
            "coffee maker",
            "air fryer",
            "robot vacuum",
            "cordless vacuum",
            "air purifier",
            "cast iron skillet",
            "blender for smoothies",
            "ergonomic office chair",
            "standing desk",
        ],
        "brands": ["dyson", "roborock", "ninja", "breville", "kitchenaid", "keurig", "yeti", "herman miller"],
    },
    "fitness_personal_care": {
        "products": [
            "garmin forerunner 265",
            "apple watch series 10",
            "cerave moisturizing cream",
            "la roche posay sunscreen",
            "oral b io toothbrush",
            "philips sonicare 9900",
        ],
        "categories": [
            "fitness watch",
            "electric toothbrush",
            "yoga mat",
            "adjustable dumbbells",
            "moisturizer for dry skin",
            "daily facial sunscreen",
        ],
        "brands": ["garmin", "apple", "oral b", "philips", "cerave", "la roche posay"],
    },
}

ALL_PRODUCTS = [p for d in DOMAINS.values() for p in d["products"]]
ALL_CATEGORIES = [c for d in DOMAINS.values() for c in d["categories"]]
ALL_BRANDS = sorted(set(b for d in DOMAINS.values() for b in d["brands"]))

RETAILERS = [
    "amazon",
    "walmart",
    "target",
    "best buy",
    "costco",
    "ebay",
    "flipkart",
    "myntra",
    "sephora",
    "rei",
    "ikea",
    "home depot",
    "nordstrom",
    "zappos",
    "newegg",
]

PRICE_POINTS = [
    "under 50",
    "under 100",
    "under 200",
    "under 500",
    "under 1000",
    "under 3000",
    "under 5000",
]

MODIFIERS_BY_DOMAIN = {
    "audio": ["black", "white", "wireless", "refurbished", "for travel", "with warranty", "2025 model"],
    "footwear_apparel": ["black", "navy blue", "size 10", "size medium", "wide fit", "waterproof", "for travel"],
    "computing_mobile": ["black", "silver", "refurbished", "with warranty", "2025 model", "256gb", "for work"],
    "home_kitchen": ["stainless steel", "black", "for small apartments", "refurbished", "with warranty", "compact"],
    "fitness_personal_care": ["black", "sensitive skin", "travel size", "with warranty", "2025 model", "bundle"],
}

INFO_TOPICS = [
    "how does active noise cancellation work",
    "what size tv for 10ft living room",
    "how to measure shoe width at home",
    "difference between arabica and robusta espresso",
    "how to descale an espresso machine",
    "what wattage air fryer is best for family of four",
    "how many lumens for living room projector",
    "what thread count sheets are coolest for summer",
    "how to wash waterproof gore tex jacket",
    "what does ip68 waterproof rating mean",
    "how long do lithium ion laptop batteries last",
    "what dpi mouse is good for graphic design",
    "how to season a cast iron skillet",
    "what size backpack fits under airplane seat",
    "how often should i replace running shoes",
    "what is refresh rate on a gaming monitor",
    "how does induction cooktop work with stainless steel",
    "what spf sunscreen is needed for daily wear",
    "how to check laptop ram compatibility",
    "what cadence sensor works with garmin watch",
]


def clean_query(text: str) -> str:
    """Normalize whitespace and strip surrounding spaces."""
    return re.sub(r"\s+", " ", text).strip()


def pick_domain(rng: random.Random) -> Tuple[str, Dict[str, List[str]]]:
    name = rng.choice(list(DOMAINS.keys()))
    return name, DOMAINS[name]


def generate_transactional(rng: random.Random, target: int) -> List[str]:
    queries = set()
    attempts = 0
    while len(queries) < target and attempts < target * 25:
        attempts += 1
        dom_name, dom = pick_domain(rng)
        prod = rng.choice(dom["products"])
        cat = rng.choice(dom["categories"])
        brand = rng.choice(dom["brands"])
        mod = rng.choice(MODIFIERS_BY_DOMAIN[dom_name])
        price = rng.choice(PRICE_POINTS)
        retailer = rng.choice(RETAILERS)

        choice = rng.randint(0, 10)
        if choice == 0:
            q = f"buy {prod}"
        elif choice == 1:
            q = f"buy {prod} {mod}"
        elif choice == 2:
            q = f"{prod} price"
        elif choice == 3:
            q = f"{prod} deal"
        elif choice == 4:
            q = f"order {prod} online"
        elif choice == 5:
            q = f"{brand} {cat}"
        elif choice == 6:
            q = f"{cat} {price}"
        elif choice == 7:
            q = f"{cat} {mod}"
        elif choice == 8:
            q = f"cheap {cat} free shipping"
        elif choice == 9:
            q = f"discount {prod} {retailer}"
        else:
            q = f"shop {brand} {cat} {price}"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def generate_informational(rng: random.Random, target: int) -> List[str]:
    queries = set(INFO_TOPICS)
    attempts = 0
    while len(queries) < target and attempts < target * 25:
        attempts += 1
        dom_name, dom = pick_domain(rng)
        prod = rng.choice(dom["products"])
        cat = rng.choice(dom["categories"])
        brand = rng.choice(dom["brands"])

        choice = rng.randint(0, 10)
        if choice == 0:
            q = f"how does {prod} work"
        elif choice == 1:
            q = f"what size {cat} should i buy"
        elif choice == 2:
            q = f"{cat} buying guide"
        elif choice == 3:
            q = f"how to clean {cat}"
        elif choice == 4:
            q = f"how to care for {brand} {cat}"
        elif choice == 5:
            q = f"{prod} specs and dimensions"
        elif choice == 6:
            q = f"{prod} battery life and features" if dom_name in ("audio", "computing_mobile", "fitness_personal_care") else f"{prod} wattage and capacity"
        elif choice == 7:
            q = f"what to look for when buying {cat}"
        elif choice == 8:
            q = f"how long does {prod} last"
        elif choice == 9:
            q = f"what comes in the box with {prod}"
        else:
            q = f"meaning of specs on {cat}"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def generate_comparison(rng: random.Random, target: int) -> List[str]:
    queries = set()
    attempts = 0
    while len(queries) < target and attempts < target * 30:
        attempts += 1
        _, dom = pick_domain(rng)
        p1, p2 = rng.sample(dom["products"], 2)
        b1, b2 = rng.sample(dom["brands"], 2)
        cat = rng.choice(dom["categories"])

        choice = rng.randint(0, 6)
        if choice == 0:
            q = f"{p1} vs {p2}"
        elif choice == 1:
            q = f"compare {p1} and {p2}"
        elif choice == 2:
            q = f"{b1} vs {b2} {cat}"
        elif choice == 3:
            q = f"which is better {b1} or {b2} {cat}"
        elif choice == 4:
            q = f"{p1} vs {p2} pros and cons"
        elif choice == 5:
            q = f"is {p1} better than {p2}"
        else:
            q = f"difference between {p1} and {p2}"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def generate_navigational(rng: random.Random, target: int) -> List[str]:
    queries = set()
    pages = [
        "login",
        "sign in",
        "official store",
        "homepage",
        "gift card balance",
        "membership page",
        "wishlist",
        "shopping cart",
        "store locator",
        "outlet store",
        "seller central",
        "app download",
        "rewards portal",
        "order history page",
    ]
    brand_pages = [
        "official website",
        "official store",
        "account login",
        "store locator",
        "outlet online",
        "gift card balance",
    ]
    attempts = 0
    while len(queries) < target and attempts < target * 30:
        attempts += 1
        _, dom = pick_domain(rng)
        brand = rng.choice(dom["brands"])
        cat = rng.choice(dom["categories"])
        retailer = rng.choice(RETAILERS)

        choice = rng.randint(0, 4)
        if choice == 0:
            q = f"{retailer} {rng.choice(pages)}"
        elif choice == 1:
            q = f"{brand} {rng.choice(brand_pages)}"
        elif choice == 2:
            q = f"{retailer} com {rng.choice(['my account', 'deals page', 'today deals', 'electronics department'])}"
        elif choice == 3:
            q = f"go to {retailer} {rng.choice(['cart', 'orders', 'saved items', 'checkout'])}"
        else:
            q = f"{brand} {cat} official store page"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def generate_support(rng: random.Random, target: int) -> List[str]:
    queries = set()
    issues = [
        "return damaged order",
        "track my shipment",
        "cancel order before shipping",
        "refund not received",
        "warranty claim",
        "missing item from package",
        "exchange wrong size",
        "customer service phone number",
        "live chat support",
        "promo code not working at checkout",
        "package marked delivered not received",
    ]
    attempts = 0
    while len(queries) < target and attempts < target * 30:
        attempts += 1
        dom_name, dom = pick_domain(rng)
        prod = rng.choice(dom["products"])
        brand = rng.choice(dom["brands"])
        retailer = rng.choice(RETAILERS)

        if dom_name in ("audio", "computing_mobile", "fitness_personal_care"):
            prod_issues = ["warranty claim", "not turning on", "troubleshooting", "bluetooth pairing issue", "replacement parts", "repair center"]
        elif dom_name == "home_kitchen":
            prod_issues = ["warranty claim", "error code troubleshooting", "replacement parts", "descaling problem", "not powering on"]
        else:
            prod_issues = ["size exchange", "return label", "warranty claim", "stitching defect", "damaged item replacement"]

        choice = rng.randint(0, 4)
        if choice == 0:
            q = f"{retailer} {rng.choice(issues)}"
        elif choice == 1:
            q = f"how to {rng.choice(issues)} on {retailer}"
        elif choice == 2:
            q = f"{prod} {rng.choice(prod_issues)}"
        elif choice == 3:
            q = f"{brand} customer support {rng.choice(['email', 'phone', 'warranty registration', 'return label'])}"
        else:
            q = f"cancel {retailer} {rng.choice(['subscription', 'membership', 'auto renewal', 'pending order'])}"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def generate_ambiguous(rng: random.Random, target: int) -> List[str]:
    """Generate realistic mixed-intent queries to produce meaningful soft labels."""
    queries = set()
    attempts = 0
    while len(queries) < target and attempts < target * 30:
        attempts += 1
        _, dom = pick_domain(rng)
        prod = rng.choice(dom["products"])
        cat = rng.choice(dom["categories"])
        brand = rng.choice(dom["brands"])
        price = rng.choice(PRICE_POINTS)
        retailer = rng.choice(RETAILERS)

        choice = rng.randint(0, 13)
        if choice == 0:
            q = f"best {cat} for {rng.choice(['beginners', 'everyday use', 'travel', 'home office'])} {price}"
        elif choice == 1:
            q = f"is {prod} worth buying in 2026"
        elif choice == 2:
            q = f"{prod} review and current price"
        elif choice == 3:
            q = f"top rated {cat} what should i get"
        elif choice == 4:
            q = f"alternatives to {prod} {price}"
        elif choice == 5:
            q = f"cheaper alternative to {prod} to buy"
        elif choice == 6:
            q = f"should i buy {prod} or wait for sale"
        elif choice == 7:
            q = f"{retailer} return center login"
        elif choice == 8:
            q = f"{brand} warranty portal sign in"
        elif choice == 9:
            q = f"{retailer} help center track package"
        elif choice == 10:
            q = f"{retailer} {cat} clearance section"
        elif choice == 11:
            q = f"{brand} official store {cat} sale"
        elif choice == 12:
            q = f"what is {retailer} return window for {cat}"
        else:
            q = f"does {brand} warranty cover accidental damage"

        q = clean_query(q)
        if 2 <= len(q) <= 200:
            queries.add(q)
    return list(queries)


def build_dataset(seed: int, num_queries: int) -> Dict[str, List[str]]:
    rng = random.Random(seed)
    weights = {
        "transactional": 750 / 3600,
        "informational": 650 / 3600,
        "comparison": 650 / 3600,
        "navigational": 550 / 3600,
        "support": 550 / 3600,
        "ambiguous": 450 / 3600,
    }
    generators = {
        "transactional": generate_transactional,
        "informational": generate_informational,
        "comparison": generate_comparison,
        "navigational": generate_navigational,
        "support": generate_support,
        "ambiguous": generate_ambiguous,
    }

    buckets: Dict[str, List[str]] = {}
    for name, gen in generators.items():
        target = max(10, int(round(num_queries * weights[name] * 1.15)))
        buckets[name] = gen(rng, target)
    return buckets


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare raw e-commerce search queries.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--num_queries", type=int, default=3600)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    output_path = Path(args.output or cfg["paths"]["raw_queries"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    buckets = build_dataset(seed=seed, num_queries=args.num_queries)

    seen_lower = set()
    all_queries: List[str] = []
    bucket_counts: Dict[str, int] = {}

    for bucket_name, items in buckets.items():
        kept = 0
        for raw_q in items:
            q = clean_query(raw_q)
            if not (2 <= len(q) <= 200):
                continue
            key = q.lower()
            if key in seen_lower:
                continue
            seen_lower.add(key)
            all_queries.append(q)
            kept += 1
        bucket_counts[bucket_name] = kept

    assert len(all_queries) >= args.num_queries, (
        f"Generated only {len(all_queries)} unique queries, expected at least {args.num_queries}."
    )

    rng = random.Random(seed)
    rng.shuffle(all_queries)
    selected = all_queries[: args.num_queries]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "query"])
        for idx, query in enumerate(selected, start=1):
            writer.writerow([f"q_{idx:04d}", query])

    lengths = [len(q) for q in selected]
    print(f"Saved {len(selected)} unique queries to {output_path}")
    print(f"Source pool size before slicing: {len(all_queries)} | Pool breakdown: {bucket_counts}")
    print(f"Length stats -> min: {min(lengths)}, avg: {sum(lengths)/len(lengths):.1f}, max: {max(lengths)}")
    print("Sample 10 queries:")
    for i, q in enumerate(selected[:10], start=1):
        print(f"  {i:2d}. {q}")


if __name__ == "__main__":
    main()
