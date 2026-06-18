#!/usr/bin/env python3
"""Generate 100,000 fake survey responses for MiniSense.

Produces minisense/data/survey_responses.json with realistic survey data
spanning May–June 2026 across 8 businesses with month-over-month variation.
"""

import json
import os
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

random.seed(42)

NUM_RECORDS = 100_000
DATE_START = date(2026, 5, 1)
DATE_END = date(2026, 6, 30)
TOTAL_DAYS = (DATE_END - DATE_START).days + 1

CHANNELS = ["mobile", "web", "email", "in-store", "phone"]
CHANNEL_W = [35, 30, 15, 12, 8]

BUSINESSES = [
    {
        "id": "b01", "name": "QuickFit Gym", "cat": "gym", "w": 15,
        "base": [5, 8, 15, 40, 32], "shift": 0.05,
        "surveys": [("s01", "Membership Value"), ("s02", "Facility Cleanliness"), ("s03", "Trainer Satisfaction")],
    },
    {
        "id": "b02", "name": "Bella Cucina", "cat": "restaurant", "w": 18,
        "base": [8, 12, 18, 35, 27], "shift": -0.08,
        "surveys": [("s04", "Dining Experience"), ("s05", "Food Quality"), ("s06", "Takeout Satisfaction")],
    },
    {
        "id": "b03", "name": "TechZone Electronics", "cat": "retail", "w": 14,
        "base": [6, 10, 20, 38, 26], "shift": 0.10,
        "surveys": [("s07", "Purchase Experience"), ("s08", "Product Quality"), ("s09", "After-Sales Support")],
    },
    {
        "id": "b04", "name": "SereneStay Hotel", "cat": "hotel", "w": 12,
        "base": [4, 7, 14, 38, 37], "shift": -0.04,
        "surveys": [("s10", "Check-in Experience"), ("s11", "Room Comfort"), ("s12", "Overall Stay")],
    },
    {
        "id": "b05", "name": "FreshMart Grocery", "cat": "grocery", "w": 13,
        "base": [10, 15, 22, 30, 23], "shift": -0.05,
        "surveys": [("s13", "Store Experience"), ("s14", "Product Freshness"), ("s15", "Checkout Speed")],
    },
    {
        "id": "b06", "name": "Glow Salon & Spa", "cat": "salon", "w": 10,
        "base": [3, 6, 12, 35, 44], "shift": 0.03,
        "surveys": [("s16", "Service Quality"), ("s17", "Ambiance & Comfort")],
    },
    {
        "id": "b07", "name": "UrbanBrew Coffee", "cat": "cafe", "w": 10,
        "base": [7, 11, 17, 36, 29], "shift": -0.03,
        "surveys": [("s18", "Beverage Quality"), ("s19", "Cafe Experience")],
    },
    {
        "id": "b08", "name": "SwiftCare Clinic", "cat": "healthcare", "w": 8,
        "base": [12, 16, 20, 30, 22], "shift": 0.07,
        "surveys": [("s20", "Appointment Experience"), ("s21", "Doctor Consultation"), ("s22", "Wait Time Feedback")],
    },
]

# ------- FREE-TEXT TEMPLATES (topic, sentiment) -> [phrases] -------

T = {
    ("food", "pos"): [
        "The food was absolutely delicious, every dish was cooked to perfection.",
        "Really impressed with the quality of the food here.",
        "Everything we ordered was fresh and flavorful.",
        "The flavors were incredible — best meal I've had in months.",
        "Loved the food! The pasta was cooked perfectly al dente.",
        "Great portion sizes and the ingredients tasted very fresh.",
        "Superb food. The chef clearly knows what they're doing.",
        "Every single dish was a delight. Can't recommend enough.",
        "Amazing flavors and beautiful presentation on every plate.",
        "The menu has great variety and everything tastes homemade.",
        "Fresh ingredients, bold flavors — this place nails it.",
        "The food exceeded my expectations in every way.",
    ],
    ("food", "neu"): [
        "The food was okay, nothing special but not bad either.",
        "Food quality was average. Some dishes were better than others.",
        "Decent food but I've had better elsewhere for the price.",
        "The food was fine. Nothing to complain about but nothing memorable.",
        "Some items were good, others were a bit bland.",
        "Average food quality. The salad was fresh but the soup was lukewarm.",
        "Food was decent enough for a quick meal.",
        "It was an okay meal. Not the best, not the worst.",
        "The food met my basic expectations but didn't wow me.",
        "Not bad, not amazing. Solid middle-of-the-road.",
    ],
    ("food", "neg"): [
        "The food was terrible. My dish was cold and tasteless.",
        "Very disappointing food quality. The chicken was undercooked.",
        "I wouldn't recommend the food here. Everything was bland and overcooked.",
        "Absolutely horrible food. I couldn't finish my meal.",
        "The food was greasy and had no flavor whatsoever.",
        "My dish tasted like it was reheated from yesterday.",
        "The food quality has gone downhill. Very disappointing.",
        "Worst meal I've had in a long time. The pasta was mushy.",
        "Food was inedible. I found a hair in my soup.",
        "The food was so bad we asked for a refund.",
        "Portion was tiny and the taste was mediocre at best.",
        "Stale bread and watered-down drinks. Very poor quality.",
    ],
    ("wait", "pos"): [
        "We were seated immediately and our food came out super fast.",
        "No wait at all! The service was incredibly quick.",
        "Got my order within minutes. Very efficient.",
        "Barely had to wait. They really have their process down.",
        "Quick service from start to finish. Really appreciate that.",
        "Zero wait time even during peak hours. Impressive.",
        "Everything was prompt and well-organized.",
        "Fast and efficient service, didn't have to wait at all.",
        "I was impressed by how fast everything was.",
        "The wait was minimal and the staff kept us updated.",
    ],
    ("wait", "neu"): [
        "The wait was reasonable, about what I expected.",
        "Had to wait a bit but it wasn't too bad.",
        "Wait time was average. Not fast but not unreasonably slow.",
        "There was a short wait but it was manageable.",
        "Waited about 15 minutes which seems normal.",
        "Not the fastest service but I wasn't in a rush.",
        "Moderate wait time. Could be improved but not a dealbreaker.",
        "The wait could have been shorter but it was acceptable.",
    ],
    ("wait", "neg"): [
        "The wait was absolutely ridiculous. Over an hour for a simple order.",
        "Waited forever to be served. Completely unacceptable.",
        "I waited 45 minutes just to be acknowledged. Terrible.",
        "The wait time was way too long. I almost walked out.",
        "Extremely slow service. We waited over 30 minutes for drinks.",
        "They clearly don't have enough staff — the wait was painful.",
        "I wasted my entire lunch break just waiting.",
        "Unacceptably long wait times. Never coming back.",
        "Waited and waited. No one seemed to care.",
        "Half an hour just to place an order. Ridiculous.",
        "The queue was insane and they did nothing to manage it.",
    ],
    ("staff", "pos"): [
        "The staff were incredibly friendly and helpful throughout.",
        "Everyone was polite and professional.",
        "The team was so welcoming. They made us feel like VIPs.",
        "Staff went above and beyond to accommodate our requests.",
        "Amazing customer service from the staff. Truly outstanding.",
        "Employees were knowledgeable and very patient with my questions.",
        "Such warm and attentive staff. Really special experience.",
        "I was greeted with a genuine smile and the service was impeccable.",
        "The staff remembered my name from a previous visit. Lovely touch.",
        "Friendly, professional, and efficient staff. A+ service.",
        "The manager personally checked in on us. Great leadership.",
        "Everyone was so helpful and made sure we were comfortable.",
    ],
    ("staff", "neu"): [
        "Staff was okay. Not particularly friendly but not rude either.",
        "The employees seemed a bit indifferent but got the job done.",
        "Service was adequate. Staff were polite but not very engaging.",
        "Didn't have much interaction with staff but no complaints.",
        "Staff was average. Nothing stood out positively or negatively.",
        "They were professional enough but lacked warmth.",
        "The staff seemed busy and a bit distracted.",
        "Neutral experience with the staff. Just the basics.",
    ],
    ("staff", "neg"): [
        "The staff were incredibly rude and dismissive.",
        "Terrible customer service. The cashier was openly hostile.",
        "Staff completely ignored us for the first 20 minutes.",
        "Very unprofessional behavior from the employees.",
        "The waiter had a terrible attitude and rolled his eyes.",
        "I was treated very poorly by the staff. Felt unwelcome.",
        "Rude and unhelpful employees. Management needs to train them.",
        "Got into an argument with the staff about my order.",
        "The receptionist was condescending and dismissive.",
        "Staff made mistakes and then blamed me for the confusion.",
        "Worst customer service I've ever experienced.",
    ],
    ("clean", "pos"): [
        "The place was spotlessly clean. Very well maintained.",
        "Everything was tidy and hygienic. Great attention to cleanliness.",
        "Impressed by how clean and organized everything was.",
        "Restrooms were sparkling clean, which is always a good sign.",
        "The facility is clearly well-maintained and sanitized regularly.",
        "Cleanliness is clearly a priority here and it shows.",
        "The space was immaculate. Not a speck of dust anywhere.",
        "Very hygienic environment. Felt safe and comfortable.",
        "Clean floors, clean tables, clean restrooms — perfect.",
    ],
    ("clean", "neu"): [
        "Cleanliness was acceptable but could be better in some areas.",
        "The main area was clean but the restroom needed attention.",
        "Reasonably clean overall, though I noticed some dust.",
        "Cleanliness was average. Not dirty but not spotless either.",
        "Some areas were clean, others not so much.",
        "The place could use a deeper clean but it was passable.",
    ],
    ("clean", "neg"): [
        "The place was filthy. Tables hadn't been wiped and floors were sticky.",
        "Disgusting hygiene standards. I saw cockroaches near the counter.",
        "The restroom was absolutely revolting. Avoid at all costs.",
        "Very dirty and unkempt. Clearly not cleaned in a while.",
        "Sticky tables, dirty floors, and the smell was awful.",
        "The equipment was grimy and clearly not sanitized.",
        "Cleanliness is a serious issue here. Health hazard waiting to happen.",
        "Found crumbs and stains all over our table. Gross.",
        "The place needs a serious deep clean. Very unhygienic.",
    ],
    ("price", "pos"): [
        "Great value for money. You get a lot for what you pay.",
        "Prices are very reasonable considering the quality.",
        "Excellent pricing. Much cheaper than competitors.",
        "Worth every penny. The value here is outstanding.",
        "Fair prices and frequent deals make this place a steal.",
        "The price-to-quality ratio is excellent here.",
        "Affordable and high quality. Can't ask for more.",
        "Their pricing is very transparent with no hidden charges.",
        "Love the membership pricing — very competitive.",
        "I was pleasantly surprised by how affordable everything was.",
    ],
    ("price", "neu"): [
        "Prices are about average for this type of place.",
        "Not cheap but not overly expensive either.",
        "The pricing is fair but I've seen better deals elsewhere.",
        "You get what you pay for. Nothing more, nothing less.",
        "Some items are well-priced, others feel a bit steep.",
        "The cost is reasonable but I wish they had more deals.",
    ],
    ("price", "neg"): [
        "Way overpriced for what you get. Not worth it at all.",
        "The prices are absolutely insane. Complete rip-off.",
        "Terrible value for money. I'll never pay these prices again.",
        "The hidden fees made the final bill outrageous.",
        "They keep raising prices while quality keeps dropping.",
        "Extremely overpriced. Much better value elsewhere.",
        "I feel robbed. Prices don't match the experience.",
        "Not worth the money. Competitors offer more for less.",
        "The membership fee increased with no improvements. Unacceptable.",
        "I was shocked at how expensive everything was for mediocre quality.",
    ],
    ("ambiance", "pos"): [
        "The ambiance was wonderful — cozy lighting and great music.",
        "Beautiful decor and a really relaxing atmosphere.",
        "The vibe here is amazing. Perfect for a relaxing evening.",
        "Loved the aesthetic. Very modern and tastefully decorated.",
        "The atmosphere is warm and inviting. Felt right at home.",
        "Great ambiance with comfortable seating and pleasant music.",
        "Beautiful interior design. It's a feast for the eyes.",
        "The lighting, music, and decor all create a perfect mood.",
        "Such a lovely environment. Makes the whole experience better.",
    ],
    ("ambiance", "neu"): [
        "The ambiance was okay. Nothing particularly special.",
        "Average atmosphere. Not bad but not memorable.",
        "The place looks fine but could use some updating.",
        "Decent ambiance but it was a bit noisy at times.",
        "The environment is functional but lacks character.",
    ],
    ("ambiance", "neg"): [
        "The place was way too loud. Couldn't hear myself think.",
        "Terrible ambiance — harsh lighting and uncomfortable seating.",
        "The decor is outdated and the whole place feels run-down.",
        "Very unpleasant atmosphere. Smelled bad and too crowded.",
        "Cramped seating and poor ventilation made it uncomfortable.",
        "The music was way too loud and the temperature was freezing.",
        "The noise level was unbearable. Not relaxing at all.",
    ],
    ("product", "pos"): [
        "The product quality is excellent. Very well made and durable.",
        "Really happy with my purchase. Top-notch quality.",
        "Everything I've bought here has been high quality and long-lasting.",
        "Great selection of quality products. Always satisfied.",
        "The build quality is impressive. Feels very premium.",
        "Products work exactly as advertised. No complaints.",
        "Top-quality merchandise. I keep coming back for a reason.",
        "Excellent quality control. Never received a defective item.",
    ],
    ("product", "neu"): [
        "Product quality is decent but nothing extraordinary.",
        "Some products are great, others feel cheaply made.",
        "Average quality. Works fine but doesn't feel premium.",
        "The products are okay for the price point.",
        "Quality is acceptable but there's room for improvement.",
        "Mixed bag on product quality. Hit or miss.",
    ],
    ("product", "neg"): [
        "The product broke within a week. Terrible quality.",
        "Very cheaply made products. Not worth the money.",
        "Extremely poor quality control. Had to return multiple items.",
        "The product fell apart after minimal use. Total waste.",
        "I'm really disappointed with the quality. Feels like a knockoff.",
        "My purchase stopped working after just two uses.",
        "Terrible craftsmanship. Stitching came undone immediately.",
        "The product doesn't match the description at all. Misleading.",
    ],
    ("service", "pos"): [
        "Customer service was exceptional. They resolved my issue immediately.",
        "The support team went out of their way to help me.",
        "Fantastic customer service. They followed up to make sure I was happy.",
        "I had a problem and they handled it perfectly. Very responsive.",
        "Quick response to my complaint and they made it right.",
        "The customer service team is incredibly knowledgeable and patient.",
        "They handled my return with no hassle whatsoever.",
        "A+ customer service. They treat every customer like family.",
        "My issue was resolved on the first call. Very efficient.",
        "They really care about their customers.",
    ],
    ("service", "neu"): [
        "Customer service was adequate. Got the basics done.",
        "The support was okay but it took a while to get a response.",
        "Average customer service experience. Nothing special.",
        "They helped me eventually but I had to follow up multiple times.",
        "Decent support but the hold time was a bit long.",
    ],
    ("service", "neg"): [
        "Customer service was non-existent. Nobody responded to my emails.",
        "Worst customer service ever. They refused to help.",
        "I've been trying to reach support for weeks. No response.",
        "They were completely unhelpful and showed zero empathy.",
        "My complaint was ignored and they never followed up.",
        "Customer service hung up on me twice. Unacceptable.",
        "They refused to honor their own return policy.",
        "Getting help here is impossible. Their system is broken.",
        "I filed a complaint three weeks ago and still no response.",
        "They don't care about customers at all. Pure negligence.",
    ],
}

# Category → relevant topics
CAT_TOPICS = {
    "restaurant": ["food", "wait", "staff", "clean", "price", "ambiance", "service"],
    "gym": ["product", "clean", "staff", "price", "service", "ambiance"],
    "retail": ["product", "staff", "price", "service", "wait"],
    "hotel": ["clean", "staff", "price", "ambiance", "service", "wait"],
    "grocery": ["food", "clean", "staff", "price", "wait", "service"],
    "salon": ["service", "clean", "staff", "price", "ambiance"],
    "cafe": ["food", "wait", "staff", "clean", "price", "ambiance"],
    "healthcare": ["wait", "staff", "clean", "price", "service"],
}

SENT_MAP = {"positive": "pos", "neutral": "neu", "negative": "neg"}

EXTRAS_POS = [
    " Would definitely recommend!", " Keep up the excellent work.",
    " Five stars from me.", " Exceeded all my expectations.",
    " Already planning my next visit.", " I'm a customer for life.",
    " Told all my friends about this place.", " Truly exceptional.",
]
EXTRAS_NEU = [
    " It is what it is.", " Might give it another try.",
    " Room for improvement.", " Not sure if I'd return.",
    " Could go either way.", " Nothing special.",
]
EXTRAS_NEG = [
    " Will not be returning.", " Extremely disappointed.",
    " Would not recommend.", " Management needs to step up.",
    " Never again.", " Total waste of time and money.",
    " Hope they address these issues.", " Would give zero stars if I could.",
]

MIXED = [
    "The food was great but the wait time was too long.",
    "Loved the ambiance but the service was slow.",
    "Good prices but the quality could be better.",
    "Staff were friendly but the facilities need an upgrade.",
    "Great location but the place could be cleaner.",
    "Nice atmosphere but the food was disappointing.",
    "The product is good but customer service needs improvement.",
    "Decent overall but the pricing felt high for what we got.",
    "Service was excellent but the portions were too small.",
    "Clean and well-organized but the staff seemed overwhelmed.",
    "Beautiful place but the noise level was excessive.",
    "Good variety but the checkout process was painfully slow.",
    "The trainer was great but the equipment needs replacing.",
    "Friendly staff but they kept getting my order wrong.",
    "The coffee was excellent but the pastries were stale.",
    "Great doctor but the wait was unreasonable.",
    "The room was comfortable but the walls were paper-thin.",
    "Fresh produce but the store layout is confusing.",
]


def sentiment_for_rating(rating):
    if rating <= 2: return "negative"
    if rating == 3: return "neutral"
    return "positive"


def adjusted_dist(base, dt):
    """Adjust rating distribution for month and add daily noise."""
    b = list(base)
    biz_shift = 0
    if dt.month == 6:
        biz_shift = 1  # Flag for caller
    noise = [random.uniform(-1.5, 1.5) for _ in range(5)]
    return [max(0.5, v + n) for v, n in zip(b, noise)], biz_shift


def gen_text(cat, sent):
    """Generate varied free text."""
    s = SENT_MAP[sent]
    topics = CAT_TOPICS.get(cat, ["service", "staff", "price"])
    strategy = random.random()

    if strategy < 0.40:
        topic = random.choice(topics)
        key = (topic, s)
        return random.choice(T.get(key, T[("service", s)]))

    elif strategy < 0.65:
        topic = random.choice(topics)
        key = (topic, s)
        text = random.choice(T.get(key, T[("service", s)]))
        if sent == "positive": text += random.choice(EXTRAS_POS)
        elif sent == "negative": text += random.choice(EXTRAS_NEG)
        else: text += random.choice(EXTRAS_NEU)
        return text

    elif strategy < 0.82:
        t1, t2 = random.sample(topics, min(2, len(topics)))
        p1 = random.choice(T.get((t1, s), T[("service", s)]))
        p2 = random.choice(T.get((t2, s), T[("staff", s)]))
        return p1 + " Also, " + p2[0].lower() + p2[1:]

    elif strategy < 0.92 and sent in ("neutral", "positive"):
        return random.choice(MIXED)

    else:
        if sent == "positive":
            return random.choice([
                "Absolutely loved it!", "10/10 would come again.",
                "Perfect experience.", "Highly recommend!",
                "Everything was perfect.", "Fantastic. No complaints.",
                "Wonderful place. Top marks.", "Love it here.",
                "Just perfect.", "Couldn't be happier.",
                "Outstanding!", "Exceeded expectations!",
            ])
        elif sent == "negative":
            return random.choice([
                "Terrible. Just terrible.", "Never coming back.",
                "0/10. Awful experience.", "Waste of money.",
                "Horrible. Don't bother.", "Absolutely dreadful.",
                "The worst.", "Do not recommend.",
                "Deeply disappointed.", "Avoid this place.",
                "Complete disaster.", "Save your money.",
            ])
        else:
            return random.choice([
                "It was okay.", "Nothing special.", "Meh.",
                "So-so experience.", "Average at best.",
                "Not great, not terrible.", "It was fine I guess.",
                "Could be better, could be worse.", "Just okay.",
                "Fair enough.", "Unremarkable.",
            ])


def main():
    print(f"Generating {NUM_RECORDS:,} survey responses...")

    biz_weights = [b["w"] for b in BUSINESSES]
    records = []

    for i in range(NUM_RECORDS):
        biz = random.choices(BUSINESSES, weights=biz_weights, k=1)[0]

        day_offset = random.randint(0, TOTAL_DAYS - 1)
        dt = DATE_START + timedelta(days=day_offset)

        base = list(biz["base"])
        if dt.month == 6:
            shift = biz["shift"]
            transfer = abs(shift) * 100
            if shift > 0:
                base[0] = max(1, base[0] - transfer * 0.4)
                base[1] = max(1, base[1] - transfer * 0.3)
                base[3] += transfer * 0.3
                base[4] += transfer * 0.4
            else:
                base[3] = max(1, base[3] - transfer * 0.3)
                base[4] = max(1, base[4] - transfer * 0.4)
                base[0] += transfer * 0.4
                base[1] += transfer * 0.3

        noise = [random.uniform(-1, 1) for _ in range(5)]
        dist = [max(0.5, v + n) for v, n in zip(base, noise)]
        rating = random.choices([1, 2, 3, 4, 5], weights=dist, k=1)[0]

        # CSAT correlated with rating ±1
        csat_offset = random.choices([-1, 0, 0, 0, 1], weights=[10, 25, 30, 25, 10])[0]
        csat = max(1, min(5, rating + csat_offset))

        sid, sname = random.choice(biz["surveys"])
        channel = random.choices(CHANNELS, weights=CHANNEL_W, k=1)[0]
        sent = sentiment_for_rating(rating)
        text = gen_text(biz["cat"], sent)

        records.append({
            "response_id": f"r{i+1:06d}",
            "date": dt.isoformat(),
            "business_id": biz["id"],
            "business_name": biz["name"],
            "survey_id": sid,
            "survey_name": sname,
            "rating": rating,
            "csat_score": csat,
            "response_channel": channel,
            "free_text": text,
        })

    # Write
    out = Path(__file__).parent / "survey_responses.json"
    with open(out, "w") as f:
        json.dump(records, f, separators=(",", ":"), ensure_ascii=False)

    mb = os.path.getsize(out) / (1024 * 1024)
    print(f"Wrote {len(records):,} records to {out} ({mb:.1f} MB)")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("DATA DISTRIBUTION SUMMARY")
    print("=" * 60)

    bc = Counter(r["business_name"] for r in records)
    print("\nBusiness Distribution:")
    for n, c in bc.most_common():
        print(f"  {n:<25s} {c:>6,} ({c/NUM_RECORDS*100:.1f}%)")

    rc = Counter(r["rating"] for r in records)
    print("\nRating Distribution:")
    for v in sorted(rc):
        print(f"  {v} star: {rc[v]:>6,} ({rc[v]/NUM_RECORDS*100:.1f}%)")

    cc = Counter(r["csat_score"] for r in records)
    print("\nCSAT Distribution:")
    for v in sorted(cc):
        print(f"  CSAT {v}: {cc[v]:>6,} ({cc[v]/NUM_RECORDS*100:.1f}%)")

    mc = Counter("May" if r["date"][:7] == "2026-05" else "June" for r in records)
    print(f"\nMonthly: May={mc['May']:,} June={mc['June']:,}")

    chc = Counter(r["response_channel"] for r in records)
    print("\nChannels:", dict(chc.most_common()))

    # MoM rating
    bm = defaultdict(list)
    bj = defaultdict(list)
    for r in records:
        if r["date"][:7] == "2026-05":
            bm[r["business_name"]].append(r["rating"])
        else:
            bj[r["business_name"]].append(r["rating"])

    print("\nMonth-over-Month Avg Rating:")
    for n in sorted(bm):
        ma = sum(bm[n]) / len(bm[n])
        ja = sum(bj[n]) / len(bj[n]) if bj[n] else 0
        d = ja - ma
        arrow = "↑" if d > 0.02 else ("↓" if d < -0.02 else "→")
        print(f"  {n:<25s} May:{ma:.2f} Jun:{ja:.2f} {arrow} ({d:+.2f})")

    sc = Counter(r["survey_name"] for r in records)
    print("\nSurvey Distribution:")
    for sn, c in sc.most_common():
        print(f"  {sn:<30s} {c:>5,}")

    print("=" * 60)


if __name__ == "__main__":
    main()
