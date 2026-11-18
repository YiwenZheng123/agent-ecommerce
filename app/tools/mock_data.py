"""Deterministic mock data: orders 1001-1020, logistics and a static product catalog.

Ownership: orders 1001-1010 are shared demo orders that any signed-in user owns (the web page
creates a fresh user id per browser, so the demos must work for everyone). Orders 1011-1020
belong to two fixed customers: odd ids to "customer-a", even ids to "customer-b".
"""

import random
import re
import zlib
from dataclasses import dataclass
from datetime import datetime, timedelta

CATEGORIES = ("electronics", "apparel", "home", "beauty", "sports", "books")

ORDER_STATUSES = ("paid", "shipped", "in_transit", "delivered", "cancelled")
_ORDER_ID_RANGE = range(1001, 1021)
_SHARED_DEMO_LAST = 1010
_BASE_DATE = datetime(2026, 10, 1)
_CARRIERS = ("SF Express", "YTO Express", "ZTO Express", "JD Logistics")
_CITIES = ("Shenzhen", "Guangzhou", "Wuhan", "Nanjing", "Shanghai", "Hangzhou", "Beijing")


@dataclass(frozen=True)
class MockProduct:
    product_id: str
    name: str
    category: str
    price: float
    stock: int
    description: str


@dataclass(frozen=True)
class MockOrderItem:
    product_id: str
    name: str
    quantity: int
    unit_price: float


@dataclass(frozen=True)
class MockOrder:
    order_id: str
    phone: str
    status: str
    items: tuple[MockOrderItem, ...]
    total_amount: float
    created_at: datetime
    owner_id: str | None  # None = shared demo order owned by every user


@dataclass(frozen=True)
class MockLogistics:
    order_id: str
    carrier: str
    tracking_no: str
    status: str
    events: tuple[dict, ...]  # newest first: {time, location, description}


# (name, category, description, price range); price and stock are seeded by product id.
_CATALOG: list[tuple[str, str, str]] = [
    ("Wireless Earbuds Pro", "electronics", "Noise-cancelling Bluetooth earbuds with a charging case."),
    ("Smart Watch S2", "electronics", "Fitness smartwatch with heart-rate and sleep tracking."),
    ("Portable Power Bank 20000mAh", "electronics", "Dual-port fast-charging power bank."),
    ("4K Action Camera", "electronics", "Waterproof 4K camera with image stabilization."),
    ("Mechanical Keyboard K8", "electronics", "Hot-swappable mechanical keyboard with RGB backlight."),
    ("Wireless Mouse M3", "electronics", "Ergonomic silent wireless mouse."),
    ("Bluetooth Speaker Mini", "electronics", "Pocket-sized speaker with 12 hours of playtime."),
    ("USB-C Hub 7-in-1", "electronics", "Hub with HDMI, SD card reader and three USB ports."),
    ("27-inch 4K Monitor", "electronics", "IPS monitor with USB-C power delivery."),
    ("Noise-Cancelling Headphones", "electronics", "Over-ear headphones with 30 hours of battery."),
    ("Tablet Air 10", "electronics", "10-inch tablet with a stylus-ready display."),
    ("Webcam HD 1080p", "electronics", "Plug-and-play webcam with a built-in microphone."),
    ("Smart Home Plug (2-pack)", "electronics", "Wi-Fi smart plugs with app and voice control."),
    ("Laptop Stand Aluminum", "electronics", "Foldable aluminum stand for 11-17 inch laptops."),
    ("Classic Cotton T-Shirt", "apparel", "Soft 100% cotton crew-neck T-shirt."),
    ("Slim Fit Jeans", "apparel", "Stretch denim jeans with a slim fit."),
    ("Waterproof Rain Jacket", "apparel", "Lightweight hooded jacket with sealed seams."),
    ("Wool Blend Scarf", "apparel", "Warm wool blend scarf in a herringbone weave."),
    ("Running Socks (3-pack)", "apparel", "Breathable cushioned running socks."),
    ("Ceramic Coffee Mug Set", "home", "Set of four 350ml ceramic mugs."),
    ("Memory Foam Pillow", "home", "Contoured memory foam pillow with a cooling cover."),
    ("LED Desk Lamp", "home", "Dimmable desk lamp with a USB charging port."),
    ("Non-Stick Frying Pan 28cm", "home", "Induction-compatible non-stick frying pan."),
    ("Bamboo Storage Box", "home", "Stackable bamboo box for kitchen or desk storage."),
    ("Hydrating Face Cream", "beauty", "Daily moisturizer with hyaluronic acid."),
    ("Vitamin C Serum", "beauty", "Brightening serum with 10% vitamin C."),
    ("Mineral Sunscreen SPF 50", "beauty", "Lightweight mineral sunscreen for sensitive skin."),
    ("Gentle Foaming Cleanser", "beauty", "Fragrance-free foaming face cleanser."),
    ("Yoga Mat 6mm", "sports", "Non-slip yoga mat with a carrying strap."),
    ("Adjustable Dumbbell Set", "sports", "Pair of adjustable dumbbells, 2-20 kg each."),
    ("Insulated Sports Bottle 750ml", "sports", "Stainless steel bottle that keeps drinks cold for 24 hours."),
    ("Resistance Bands Set", "sports", "Five resistance bands with a door anchor."),
    ("Jump Rope Speed", "sports", "Adjustable speed rope with ball bearings."),
    ("Python Crash Course", "books", "Hands-on introduction to programming with Python."),
    ("The Pragmatic Programmer", "books", "Classic guide to practical software craftsmanship."),
    ("Atomic Habits", "books", "Practical strategies for building good habits."),
    ("Deep Work", "books", "Rules for focused success in a distracted world."),
    ("Designing Data-Intensive Applications", "books", "Principles behind reliable, scalable data systems."),
]


def _stable_seed(text: str) -> int:
    """Process-independent seed (Python's hash() is salted per process)."""
    return zlib.crc32(text.encode("utf-8"))


def _build_products() -> list[MockProduct]:
    products = []
    for index, (name, category, description) in enumerate(_CATALOG, start=1):
        product_id = f"P{index:03d}"
        rng = random.Random(_stable_seed(product_id))
        products.append(
            MockProduct(
                product_id=product_id,
                name=name,
                category=category,
                price=round(rng.uniform(9.9, 499.0), 2),
                stock=rng.randint(0, 200),
                description=description,
            )
        )
    return products


PRODUCTS: list[MockProduct] = _build_products()


def search_products(keyword: str | None, category: str | None) -> list[MockProduct]:
    needle = keyword.strip().lower() if keyword else ""
    return [
        p
        for p in PRODUCTS
        if (not category or p.category == category)
        and (not needle or needle in p.name.lower() or needle in p.description.lower())
    ]


def normalize_phone(raw: str) -> str:
    phone = re.sub(r"[\s\-()]", "", raw)
    for prefix in ("+86", "86"):
        if phone.startswith(prefix) and len(phone) - len(prefix) == 11:
            return phone[len(prefix):]
    return phone


def mask_phone(phone: str) -> str:
    return f"{phone[:3]}****{phone[-4:]}"


def _build_order(order_id: str) -> MockOrder:
    rng = random.Random(int(order_id))
    status = rng.choice(ORDER_STATUSES)
    if order_id == "1001":
        status = "in_transit"
    items = tuple(
        MockOrderItem(p.product_id, p.name, rng.randint(1, 3), p.price)
        for p in rng.sample(PRODUCTS, rng.randint(1, 3))
    )
    total = round(sum(i.quantity * i.unit_price for i in items), 2)
    created_at = _BASE_DATE + timedelta(days=rng.randint(0, 30), minutes=rng.randint(0, 1439))
    return MockOrder(
        order_id, "1380000" + order_id, status, items, total, created_at, _owner_of(order_id)
    )


def _owner_of(order_id: str) -> str | None:
    n = int(order_id)
    if n <= _SHARED_DEMO_LAST:
        return None
    return "customer-a" if n % 2 else "customer-b"


def owns_order(order: MockOrder | None, user_id: str) -> bool:
    """The single ownership rule; every order-related tool calls it.

    A blank user_id owns nothing: identity is injected by the server, so an empty value means
    the injection is broken, and letting it through would disable the check.
    """
    if order is None or not user_id.strip():
        return False
    return order.owner_id is None or order.owner_id == user_id


_ORDERS: dict[str, MockOrder] = {str(n): _build_order(str(n)) for n in _ORDER_ID_RANGE}


def get_order(order_id: str) -> MockOrder | None:
    return _ORDERS.get(order_id)


def list_orders_for(user_id: str) -> list[MockOrder]:
    """Orders the user owns (same rule as owns_order), newest first."""
    owned = [o for o in _ORDERS.values() if owns_order(o, user_id)]
    return sorted(owned, key=lambda o: o.created_at, reverse=True)


def find_order_by_phone(phone: str) -> MockOrder | None:
    return next((o for o in _ORDERS.values() if o.phone == phone), None)


def get_logistics(order_id: str) -> MockLogistics | None:
    order = get_order(order_id)
    if order is None or order.status in ("paid", "cancelled"):
        return None
    rng = random.Random(int(order_id) + 7919)
    cities = rng.sample(_CITIES, 3)
    t0 = order.created_at + timedelta(hours=rng.randint(6, 30))
    steps = [(t0, cities[0], "Package picked up by the carrier.")]
    if order.status in ("in_transit", "delivered"):
        t1 = t0 + timedelta(hours=rng.randint(8, 20))
        t2 = t1 + timedelta(hours=rng.randint(10, 30))
        steps.append((t1, cities[0], "Departed from the sorting center."))
        steps.append((t2, cities[1], "Arrived at the transit hub."))
    if order.status == "delivered":
        t3 = steps[-1][0] + timedelta(hours=rng.randint(10, 40))
        steps.append((t3, cities[2], "Delivered. Signed for by recipient."))
    events = tuple(
        {"time": t.isoformat(), "location": loc, "description": desc}
        for t, loc, desc in reversed(steps)
    )
    return MockLogistics(
        order_id=order_id,
        carrier=rng.choice(_CARRIERS),
        tracking_no=f"{rng.choice(['SF', 'YT', 'ZT', 'JD'])}{rng.randint(10**11, 10**12 - 1)}",
        status=order.status,
        events=events,
    )
