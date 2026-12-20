from django.shortcuts import render
from .models import ModerationLog
from .pipeline import run_detoxiai_pipeline, LANGUAGE_LABELS, TONE_WRAPPERS


def index(request):
    result = None
    form_data = {
        "text": "",
        "language": "en",
        "tone_style": "polite",
    }

    if request.method == "POST":
        text = request.POST.get("text", "").strip()
        language = request.POST.get("language", "en")
        tone_style = request.POST.get("tone_style", "polite")
        form_data = {"text": text, "language": language, "tone_style": tone_style}

        if text:
            result = run_detoxiai_pipeline(text, language, tone_style)
            ModerationLog.objects.create(
                original_text=result["original_text"],
                language=result["language_label"],
                tone_style=result["tone_style"],
                normalized_text=result["stage2_punctuation"],
                detoxified_text=result["detoxified_text"],
                toxicity_score=result["toxicity_score"],
                semantic_preservation=result["semantic_preservation"],
                latency_ms=result["latency_ms"],
                flagged_terms=", ".join(f["matched_term"] for f in result["flagged"]),
            )

    recent_logs = ModerationLog.objects.order_by("-created_at")[:5]

    return render(request, "moderator/index.html", {
        "result": result,
        "form_data": form_data,
        "languages": LANGUAGE_LABELS,
        "tones": list(TONE_WRAPPERS.keys()),
        "recent_logs": recent_logs,
    })