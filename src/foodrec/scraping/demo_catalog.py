"""Catalogo de demonstracao, so para verificar o pipeline e rodar os testes.

Existe para `make synth`, `make train-*` e o pytest rodarem sem credenciais externas. Os
numeros do relatorio vem de `kaggle_ubereats` e do Yelp, nao daqui. Os cardapios trazem
pratos reais por tipo de cozinha porque o gerador so produz estrutura interessante se o
catalogo tiver contraste de categoria, atributo e preco.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (secao da fonte, nome, faixa de preco). A secao imita o rotulo ruidoso de um cardapio
# real -- inclusive rotulos inuteis como "Popular", para exercitar a taxonomia.
MENUS: dict[str, list[tuple[str, str, float, float]]] = {
    "pizza": [
        ("Pizzas", "Margherita Pizza", 14, 22), ("Pizzas", "Pepperoni Pizza", 16, 25),
        ("Pizzas", "Four Cheese Pizza", 17, 26), ("Pizzas", "Veggie Supreme Pizza", 16, 24),
        ("Pizzas", "Spicy Calabresa Pizza", 17, 26), ("Pizzas", "BBQ Chicken Pizza", 18, 27),
        ("Appetizers", "Garlic Bread", 5, 9), ("Appetizers", "Mozzarella Sticks", 7, 12),
        ("Appetizers", "Bruschetta", 6, 11), ("Sides", "House Salad", 6, 11),
        ("Desserts", "Tiramisu", 7, 12), ("Desserts", "Chocolate Brownie", 6, 10),
        ("Drinks", "Coca Cola", 2, 4), ("Drinks", "Draft Beer", 5, 9),
        ("Drinks", "House Red Wine", 8, 14), ("Drinks", "Sparkling Water", 2, 4),
        ("Popular", "Family Size Pepperoni Pizza", 26, 38),
    ],
    "hamburguer": [
        ("Burgers", "Classic Cheeseburger", 10, 16), ("Burgers", "Double Bacon Burger", 13, 20),
        ("Burgers", "Spicy Jalapeno Burger", 12, 18), ("Burgers", "Veggie Black Bean Burger", 11, 17),
        ("Burgers", "Mushroom Swiss Burger", 12, 19), ("Sides", "French Fries", 3, 6),
        ("Sides", "Onion Rings", 4, 7), ("Sides", "Sweet Potato Fries", 5, 8),
        ("Sides", "Coleslaw", 3, 5), ("Desserts", "Vanilla Milkshake", 5, 9),
        ("Desserts", "Apple Pie", 5, 8), ("Drinks", "Fountain Soda", 2, 4),
        ("Drinks", "Craft IPA Beer", 6, 10), ("Drinks", "Iced Tea", 2, 4),
        ("Combos", "Burger Combo Meal", 14, 21), ("Combos", "Family Meal Deal", 30, 45),
    ],
    "japonesa": [
        ("Sushi Rolls", "California Roll", 8, 13), ("Sushi Rolls", "Spicy Tuna Roll", 9, 15),
        ("Sushi Rolls", "Salmon Avocado Roll", 10, 16), ("Sushi Rolls", "Vegetarian Roll", 7, 12),
        ("Entrees", "Chicken Teriyaki", 13, 20), ("Entrees", "Beef Yakisoba", 14, 21),
        ("Entrees", "Tofu Stir Fry", 12, 18), ("Entrees", "Tonkotsu Ramen", 13, 19),
        ("Appetizers", "Edamame", 4, 7), ("Appetizers", "Gyoza", 6, 10),
        ("Appetizers", "Miso Soup", 3, 6), ("Appetizers", "Shrimp Tempura", 8, 13),
        ("Desserts", "Mochi Ice Cream", 5, 9), ("Drinks", "Green Tea", 2, 4),
        ("Drinks", "Sake", 8, 15), ("Drinks", "Japanese Lager Beer", 5, 9),
        ("Combos", "Sushi Combo Platter", 22, 34),
    ],
    "brasileira": [
        ("Pratos", "Feijoada Completa", 16, 25), ("Pratos", "Picanha na Chapa", 22, 34),
        ("Pratos", "Frango Grelhado com Arroz", 13, 19), ("Pratos", "Moqueca de Peixe", 20, 30),
        ("Pratos", "Strogonoff de Frango", 14, 20), ("Entradas", "Coxinha", 3, 6),
        ("Entradas", "Pastel de Queijo", 4, 7), ("Entradas", "Bolinho de Bacalhau", 7, 12),
        ("Acompanhamentos", "Farofa", 3, 5), ("Acompanhamentos", "Batata Frita", 4, 7),
        ("Acompanhamentos", "Salada Verde", 5, 8), ("Sobremesas", "Pudim de Leite", 5, 8),
        ("Sobremesas", "Brigadeiro", 3, 5), ("Bebidas", "Suco de Laranja", 3, 6),
        ("Bebidas", "Cerveja Long Neck", 5, 8), ("Bebidas", "Caipirinha", 7, 12),
        ("Bebidas", "Guarana", 2, 4),
    ],
    "italiana": [
        ("Pasta", "Spaghetti Carbonara", 14, 21), ("Pasta", "Fettuccine Alfredo", 13, 20),
        ("Pasta", "Penne Arrabbiata", 12, 18), ("Pasta", "Mushroom Risotto", 15, 22),
        ("Pasta", "Lasagna Bolognese", 15, 23), ("Entrees", "Chicken Parmigiana", 16, 24),
        ("Entrees", "Grilled Salmon", 19, 28), ("Appetizers", "Caprese Salad", 8, 13),
        ("Appetizers", "Antipasti Platter", 12, 19), ("Appetizers", "Minestrone Soup", 6, 10),
        ("Sides", "Garlic Focaccia", 4, 7), ("Desserts", "Panna Cotta", 7, 11),
        ("Desserts", "Cannoli", 6, 10), ("Drinks", "House White Wine", 8, 14),
        ("Drinks", "Espresso", 2, 4), ("Drinks", "San Pellegrino", 3, 5),
    ],
    "mexicana": [
        ("Tacos", "Carne Asada Tacos", 10, 16), ("Tacos", "Spicy Chicken Tacos", 9, 15),
        ("Tacos", "Veggie Tacos", 8, 13), ("Burritos", "Beef Burrito", 11, 17),
        ("Burritos", "Bean and Cheese Burrito", 9, 14), ("Entrees", "Chicken Quesadilla", 10, 16),
        ("Entrees", "Enchiladas Verdes", 13, 19), ("Appetizers", "Guacamole and Chips", 6, 11),
        ("Appetizers", "Jalapeno Poppers", 6, 10), ("Appetizers", "Tortilla Soup", 5, 9),
        ("Sides", "Mexican Rice", 3, 5), ("Sides", "Refried Beans", 3, 5),
        ("Desserts", "Churros", 5, 8), ("Drinks", "Horchata", 3, 6),
        ("Drinks", "Margarita", 8, 13), ("Drinks", "Mexican Beer", 5, 8),
    ],
    "saudavel": [
        ("Bowls", "Quinoa Power Bowl", 11, 17), ("Bowls", "Grilled Chicken Bowl", 12, 18),
        ("Bowls", "Poke Salmon Bowl", 14, 21), ("Bowls", "Vegan Buddha Bowl", 11, 17),
        ("Salads", "Kale Caesar Salad", 10, 15), ("Salads", "Greek Salad", 9, 14),
        ("Salads", "Cobb Salad", 11, 16), ("Wraps", "Grilled Veggie Wrap", 9, 14),
        ("Wraps", "Turkey Avocado Wrap", 10, 15), ("Sides", "Steamed Broccoli", 4, 6),
        ("Sides", "Hummus and Veggies", 5, 8), ("Drinks", "Green Detox Juice", 6, 10),
        ("Drinks", "Berry Smoothie", 6, 10), ("Drinks", "Coconut Water", 3, 5),
        ("Desserts", "Greek Yogurt Parfait", 5, 8),
    ],
    "padaria": [
        ("Breakfast", "Avocado Toast", 8, 13), ("Breakfast", "Pancake Stack", 8, 13),
        ("Breakfast", "Bacon Egg Sandwich", 7, 11), ("Breakfast", "Granola Bowl", 6, 10),
        ("Sandwiches", "Turkey Club Sandwich", 9, 14), ("Sandwiches", "Grilled Cheese", 6, 10),
        ("Sandwiches", "Caprese Panini", 8, 13), ("Pastries", "Butter Croissant", 3, 5),
        ("Pastries", "Pain au Chocolat", 4, 6), ("Pastries", "Cinnamon Roll", 4, 7),
        ("Pastries", "Blueberry Muffin", 3, 5), ("Coffee", "Latte", 4, 6),
        ("Coffee", "Cold Brew Coffee", 4, 6), ("Coffee", "Cappuccino", 4, 6),
        ("Drinks", "Fresh Orange Juice", 4, 7),
    ],
    "bar": [
        ("Wings", "Buffalo Wings", 10, 16), ("Wings", "BBQ Wings", 10, 16),
        ("Appetizers", "Loaded Nachos", 9, 15), ("Appetizers", "Fried Calamari", 11, 17),
        ("Appetizers", "Charcuterie Board", 16, 26), ("Appetizers", "Spinach Artichoke Dip", 8, 13),
        ("Entrees", "Ribeye Steak", 24, 38), ("Entrees", "Fish and Chips", 14, 21),
        ("Entrees", "BBQ Ribs Platter", 20, 30), ("Sides", "Truffle Fries", 6, 10),
        ("Beer", "Draft Lager", 5, 8), ("Beer", "Craft Stout", 6, 10),
        ("Cocktails", "Old Fashioned", 10, 16), ("Cocktails", "Mojito", 9, 14),
        ("Cocktails", "Virgin Mojito", 6, 9), ("Drinks", "Root Beer", 3, 5),
        ("Desserts", "Chocolate Lava Cake", 7, 11),
    ],
    "doces_bolos": [
        ("Cakes", "Red Velvet Cake Slice", 5, 9), ("Cakes", "Carrot Cake Slice", 5, 9),
        ("Cakes", "New York Cheesecake", 6, 10), ("Ice Cream", "Vanilla Ice Cream", 4, 7),
        ("Ice Cream", "Chocolate Sundae", 6, 10), ("Ice Cream", "Acai Bowl", 8, 13),
        ("Cookies", "Chocolate Chip Cookie", 2, 4), ("Cookies", "Brownie Bites", 4, 7),
        ("Donuts", "Glazed Donut", 2, 4), ("Donuts", "Boston Cream Donut", 3, 5),
        ("Drinks", "Bubble Tea", 5, 8), ("Drinks", "Hot Chocolate", 4, 6),
        ("Drinks", "Iced Latte", 4, 6), ("Popular", "Birthday Cake Whole", 25, 40),
    ],
    "chinesa": [
        ("Noodles", "Chicken Lo Mein", 11, 17), ("Noodles", "Beef Chow Fun", 12, 18),
        ("Noodles", "Vegetable Chow Mein", 10, 15), ("Rice", "Shrimp Fried Rice", 12, 18),
        ("Rice", "Vegetable Fried Rice", 9, 14), ("Entrees", "General Tso Chicken", 12, 18),
        ("Entrees", "Spicy Kung Pao Chicken", 12, 18), ("Entrees", "Mapo Tofu", 11, 16),
        ("Entrees", "Sweet and Sour Pork", 12, 18), ("Appetizers", "Spring Rolls", 4, 7),
        ("Appetizers", "Pork Dumplings", 6, 10), ("Appetizers", "Hot and Sour Soup", 4, 7),
        ("Appetizers", "Wonton Soup", 4, 7), ("Drinks", "Jasmine Tea", 2, 4),
        ("Combos", "Lunch Combo Special", 10, 15),
    ],
    "arabe": [
        ("Plates", "Chicken Shawarma Plate", 12, 18), ("Plates", "Beef Kebab Plate", 14, 21),
        ("Plates", "Falafel Plate", 10, 15), ("Plates", "Lamb Gyro Plate", 14, 21),
        ("Wraps", "Chicken Shawarma Wrap", 9, 14), ("Wraps", "Falafel Wrap", 8, 12),
        ("Appetizers", "Hummus", 5, 9), ("Appetizers", "Baba Ganoush", 6, 10),
        ("Appetizers", "Tabbouleh Salad", 6, 10), ("Appetizers", "Lentil Soup", 5, 8),
        ("Appetizers", "Stuffed Grape Leaves", 6, 10), ("Sides", "Pita Bread", 2, 4),
        ("Sides", "Garlic Sauce", 1, 3), ("Desserts", "Baklava", 4, 7),
        ("Drinks", "Mint Lemonade", 3, 6), ("Drinks", "Turkish Coffee", 3, 5),
    ],
}

CITIES = [
    ("Philadelphia", 39.9526, -75.1652),
    ("New Orleans", 29.9511, -90.0715),
    ("Nashville", 36.1627, -86.7816),
    ("Tucson", 32.2226, -110.9747),
]


def load(
    n_restaurants: int = 84,
    min_items: int = 15,
    seed: int = 42,
    **_ignored,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cuisines = list(MENUS)

    rest_rows, item_rows = [], []
    for r in range(n_restaurants):
        cuisine = cuisines[r % len(cuisines)]
        city, lat, lon = CITIES[r % len(CITIES)]
        rid = f"r{r:04d}"

        # Dois restaurantes da mesma cozinha tem preco relativo parecido e absoluto
        # diferente, o que faz `price_z` carregar informacao distinta de `price`.
        tier_mult = float(rng.choice([0.75, 1.0, 1.35, 1.8]))

        template = MENUS[cuisine]
        # Cada restaurante omite alguns itens do template -- cardapios nao sao identicos.
        keep = rng.random(len(template)) > 0.15
        if keep.sum() < min_items:
            keep[:] = True

        for k, (section, name, lo, hi) in enumerate(template):
            if not keep[k]:
                continue
            price = round(float(rng.uniform(lo, hi)) * tier_mult, 2)
            item_rows.append(
                {
                    "item_id": f"{rid}_{k:03d}",
                    "restaurant_id": rid,
                    "name": name,
                    "description": f"{name} - {cuisine}",
                    "price": price,
                    "raw_category": section,
                }
            )

        rest_rows.append(
            {
                "restaurant_id": rid,
                "name": f"{cuisine.title()} House {r // len(cuisines) + 1}",
                "city": city,
                "cuisine": cuisine,
                "price_tier": int(np.clip(round(tier_mult * 2), 1, 4)),
                "lat": lat + float(rng.normal(0, 0.03)),
                "lon": lon + float(rng.normal(0, 0.03)),
            }
        )

    return pd.DataFrame(rest_rows), pd.DataFrame(item_rows)
