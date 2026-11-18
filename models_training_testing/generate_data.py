from config import settings
from PIL import Image,ImageDraw,ImageFont

settings.DATADIR/'raw'



img=Image.new("RGB",(1000,630),color=(215,232,247))
draw=ImageDraw.Draw(img)

try:
    title_font=ImageFont.truetype('arial.ttf')