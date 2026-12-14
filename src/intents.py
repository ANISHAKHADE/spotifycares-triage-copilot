"""SpotifyCares intent taxonomy.

Eight classes, derived from real inbound tweets (playback, account takeovers,
Premium billing, missing libraries, Connect/car, ads, catalog gaps, residual
feedback). Praise is folded into `other_feedback` so a cheap majority class
cannot inflate headline accuracy.
"""
from __future__ import annotations

INTENTS = [
    "playback_bug",
    "account_access",
    "billing_subscription",
    "library_playlist",
    "device_platform",
    "ads_complaint",
    "catalog_availability",
    "other_feedback",
]

INTENT_META = {
    "playback_bug": {
        "description": "Won't play, buffering, skipping, crash/freeze during playback, no audio.",
        "examples": [
            "Spotify keeps buffering every 10 seconds on wifi",
            "songs skip after 5 seconds and the app freezes",
            "I hit play and nothing happens, no sound at all",
        ],
    },
    "account_access": {
        "description": "Login, password, CSRF, hacked account, unexpected logout, email hijack.",
        "examples": [
            "someone got into my account and changed the email",
            "can't login, CSRF token is invalid when I reset password",
            "I was logged out of every device and the password doesn't work",
        ],
    },
    "billing_subscription": {
        "description": "Premium charges, refunds, family/student plans, trial, paid but still free.",
        "examples": [
            "I paid for Premium but I still can't skip songs",
            "charged twice this month, I need a refund",
            "how do I cancel my family plan without losing playlists",
        ],
    },
    "library_playlist": {
        "description": "Missing playlists, liked songs gone, library wiped, follow/save issues.",
        "examples": [
            "all my playlists disappeared after the update",
            "liked songs are gone from my library",
            "I lost every playlist when I recovered my hacked account",
        ],
    },
    "device_platform": {
        "description": "Connect, Bluetooth/car, Alexa/Roku/TV, desktop vs phone sync, casting.",
        "examples": [
            "Roku stick says my Spotify account is already in use",
            "Bluetooth in the car keeps pausing when wifi is on",
            "Alexa Echo devices keep dropping Spotify Connect",
        ],
    },
    "ads_complaint": {
        "description": "Ad frequency, volume, unskippable ads, free-tier ad experience.",
        "examples": [
            "I get an ad every two songs this is unusable",
            "ads are louder than the music",
            "same commercial on repeat every break",
        ],
    },
    "catalog_availability": {
        "description": "Song/album/podcast missing, region lock, greyed-out tracks, wrong version.",
        "examples": [
            "this album disappeared from Spotify yesterday",
            "the track is a demo not the album version",
            "why isn't this song available in my country",
        ],
    },
    "other_feedback": {
        "description": "Feature requests, how-to, praise, Wrapped, policy, residual.",
        "examples": [
            "please add a block-artist feature",
            "when is Hi-Fi coming back",
            "great work, I'll recommend Spotify to friends",
        ],
    },
}

# Runtime escalation — audited rules, not an LLM.
RISK_KEYWORDS = [
    "lawyer",
    "legal action",
    "sue you",
    "suing",
    "attorney",
    "fraud",
    "scam",
    "unauthorized charge",
    "hacked",
    "stolen",
    "compromised",
    "gdpr",
    "data breach",
    "identity theft",
    "chargeback",
    "better business bureau",
    "consumer protection",
    "report you",
]

ABSTAIN = "ABSTAIN"
