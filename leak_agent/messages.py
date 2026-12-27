"""Draft WhatsApp-style messages in English and Hinglish.

Rules for every message: friendly, short, no blame, and no numbers. A wrong
amount sent to a shop owner does more harm than no amount at all.
"""

import re

SHOP = "{shop}"  # replaced with the real name only on this computer

TEMPLATES = {
    "payment": (
        "Namaste {shop}, hope business is good. We have missed your orders lately. If anything "
        "about the pending bill needs sorting out, please tell me and we will settle it together. "
        "When is a good time to talk?",
        "Namaste {shop}, umeed hai dukaan achhi chal rahi hai. Kuch samay se aapka order kam aaya "
        "hai. Agar pending bill mein koi dikkat hai to bataiye, saath mein suljha lenge. Kab baat "
        "kar sakte hain?",
    ),
    "area": (
        "Namaste {shop}, we want to serve your area better. Have our visits, delivery or rates "
        "been a problem lately? Your honest view will help. Can I come and meet you this week?",
        "Namaste {shop}, hum aapke area mein service behtar karna chahte hain. Kya visit, delivery "
        "ya rate mein koi dikkat aa rahi hai? Khul kar bataiye. Kya is hafte milne aa sakta hoon?",
    ),
    "competitor_group": (
        "Namaste {shop}, thank you for your regular orders. I noticed you have not taken {groups} "
        "from us for a while. Is it the rate, the stock or the brand? Tell me what you need and I "
        "will try to arrange it.",
        "Namaste {shop}, aapke regular order ke liye dhanyavaad. Kaafi samay se aapne humse "
        "{groups} nahi liya. Rate, stock ya brand, kis cheez ki dikkat hai? Bataiye, main "
        "arrange karne ki koshish karunga.",
    ),
    "smaller_bills": (
        "Namaste {shop}, thank you for staying with us. Your orders have been smaller lately. Is "
        "there something you need that we are not giving you, like stock, rate or credit? I would "
        "like to help.",
        "Namaste {shop}, humare saath bane rehne ke liye dhanyavaad. Aajkal aapke order thode "
        "chhote aa rahe hain. Kya stock, rate ya credit mein kuch chahiye? Bataiye, main madad "
        "karunga.",
    ),
    "fewer_visits": (
        "Namaste {shop}, we have been getting your orders less often. Are our visits and "
        "deliveries reaching you on time? Tell me which day suits you and I will plan for it.",
        "Namaste {shop}, aajkal aapke order kam aa rahe hain. Kya humari visit aur delivery time "
        "par ho rahi hai? Aapko kaunsa din theek rahega, bataiye, main plan kar lunga.",
    ),
    "unknown": (
        "Namaste {shop}, it has been a while since your last order and we miss serving you. Is "
        "everything well at the shop? If something went wrong from our side, please tell me.",
        "Namaste {shop}, kaafi samay se aapka order nahi aaya, aapki kami mehsoos ho rahi hai. "
        "Dukaan par sab theek hai? Agar humse koi galti hui ho to zaroor bataiye.",
    ),
}


def draft(cause: str, lost_groups: list[str]) -> tuple[str, str]:
    """Return (English, Hinglish) with {shop} still in place."""
    if cause == "competitor_group" and not lost_groups:
        cause = "smaller_bills"
    english, hinglish = TEMPLATES[cause]
    return (
        english.replace("{groups}", " and ".join(lost_groups)),
        hinglish.replace("{groups}", " aur ".join(lost_groups)),
    )


def problems(message: str) -> list[str]:
    """Why a message is not safe to show. An empty list means it is fine."""
    found = []
    if SHOP not in message:
        found.append("the shop name is missing")
    if re.search(r"\d", message):
        found.append("it contains a number")
    if len(message) > 500:
        found.append("it is too long")
    if re.search(r"https?://|www\.", message):
        found.append("it contains a link")
    return found


def display_name(party: str) -> str:
    """'SHOP-012 Kanpur' -> 'SHOP-012'."""
    return party.split(" ", 1)[0]


def fill(message: str, party: str) -> str:
    return message.replace(SHOP, display_name(party))
