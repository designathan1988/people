"""Where the free sources, the scratch data and the delivery live. Every other script asks here."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOURCES = os.environ.get("PEOPLE_SOURCES", "/home/user/dl/x")
KIT = os.environ.get("PEOPLE_KIT", "/home/user/kit/kit-pessoas")
MPFB = os.path.join(SOURCES, "mpfb", "mpfb", "data")
ICT = os.path.join(SOURCES, "ict", "ICT-FaceKit-master", "FaceXModel")
CACHE = os.environ.get("PEOPLE_CACHE", "/home/user/cache")
PEOPLE = os.path.join(ROOT, "people")
STUDIO = os.path.join(ROOT, "studio")
os.makedirs(CACHE, exist_ok=True)
