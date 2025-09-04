# Controllers package for GenAI Integration Flask Service
from .api import app
from .controller import GenAIController

__all__ = ['app', 'GenAIController']
