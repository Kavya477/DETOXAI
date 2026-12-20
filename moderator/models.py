from django.db import models


class ModerationLog(models.Model):
    original_text = models.TextField()
    language = models.CharField(max_length=20)
    tone_style = models.CharField(max_length=30)
    normalized_text = models.TextField()
    detoxified_text = models.TextField()
    toxicity_score = models.FloatField()
    semantic_preservation = models.FloatField()
    latency_ms = models.FloatField()
    flagged_terms = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"[{self.language}] Score: {self.toxicity_score} ({self.created_at:%Y-%m-%d %H:%M})"