"""Demo suite: a lean core, then the bloat that `pytest --strain` asks to remove."""

import pytest

from shop.cart import COUPONS, Cart, CartError


# ----------------------------------------------------------------- legit --
def test_add_new_item():
    c = Cart()
    c.add("a", 10.0)
    assert c.skus() == ["a"]
    assert c.items["a"].qty == 1


def test_add_existing_item_increments_qty():
    c = Cart()
    c.add("a", 10.0)
    c.add("a", 10.0, qty=2)
    assert c.items["a"].qty == 3


@pytest.mark.parametrize("qty,price", [(0, 1.0), (-1, 1.0), (1, -1.0), (1, -5.0)])
def test_add_rejects(qty, price):
    with pytest.raises(CartError):
        Cart().add("a", price, qty=qty)


def test_remove_unknown_sku():
    with pytest.raises(CartError):
        Cart().remove("zzz")


def test_remove():
    c = Cart()
    c.add("a", 1.0)
    c.remove("a")
    assert c.skus() == []


SHIPPED = [(40.0, 1, 45.0), (33.333, 3, 105.0)]


def test_total_adds_shipping_under_100():
    totals = []
    for price, qty, _ in SHIPPED:
        c = Cart()
        c.add("a", price, qty=qty)
        totals.append(c.total())
    assert totals == [total for *_, total in SHIPPED]


def test_total_free_shipping_at_100():
    c = Cart()
    c.add("a", 100.0)
    assert c.total() == 100.0


def test_pct_coupon():
    c = Cart()
    c.add("a", 200.0)
    c.apply_coupon("TEN")
    assert c.total() == 180.0


def test_abs_coupon_floors_at_zero():
    c = Cart()
    c.add("a", 2.0)
    c.apply_coupon("FIVEOFF")
    assert c.total() == 5.0


def test_unknown_coupon():
    with pytest.raises(CartError):
        Cart().apply_coupon("NOPE")


@pytest.mark.strain_exempt(
    kind="source", reason="checks the coupon table, a constant with no branches"
)
def test_coupon_table():
    assert COUPONS == {"TEN": ("pct", 10), "FIVEOFF": ("abs", 5)}


# ----------------------------------------------------------------- bloat --
def test_bad_coupon_rejected():
    cart = Cart()
    with pytest.raises(CartError):
        cart.apply_coupon("NOPE")


def test_add_single_item():
    cart = Cart()
    cart.add("a", 10.0)
    assert cart.skus() == ["a"]
    assert cart.items["a"].qty == 1


def test_adding_item_to_empty_cart():
    """Verify that adding an item to an empty cart works."""
    the_cart = Cart()
    the_cart.add("a", 10.0)
    assert the_cart.skus() == ["a"]
    assert the_cart.items["a"].qty == 1


def test_total_with_shipping_small():
    c = Cart()
    c.add("x", 10.0)
    assert c.total() == 15.0


def test_total_with_shipping_medium():
    c = Cart()
    c.add("y", 60.0)
    assert c.total() == 65.0


def test_total_with_shipping_tiny():
    c = Cart()
    c.add("z", 0.5)
    assert c.total() == 5.5


def test_coupon_is_stored():
    c = Cart()
    c.apply_coupon("TEN")
    assert c.coupon == "TEN"


def test_subtotal_single():
    c = Cart()
    c.add("a", 3.0)
    assert c.subtotal() == 3.0


@pytest.mark.parametrize(
    "price,expected",
    [
        (10.0, 15.0),
        (20.0, 25.0),
        (10.0, 15.0),
    ],
)
def test_total_param(price, expected):
    c = Cart()
    c.add("a", price)
    assert c.total() == expected


def test_remove_reports_the_missing_sku():
    with pytest.raises(CartError, match="no such sku: zzz"):
        Cart().remove("zzz")
