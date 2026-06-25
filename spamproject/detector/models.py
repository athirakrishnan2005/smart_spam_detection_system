from django.db import models

class SpamMessage(models.Model):
    message = models.TextField()
    prediction = models.CharField(max_length=20)

    def __str__(self):
        return self.message[:50]