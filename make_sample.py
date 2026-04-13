import random
from PIL import Image, ImageDraw, ImageFont

def make_sample(path="sample_prescription.png"):
    W,H=800,600
    img=Image.new("RGB",(W,H),color=(252,252,248))
    draw=ImageDraw.Draw(img)
    try:
        ft=ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf",24)
        fb=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",17)
        fs=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",14)
    except:
        ft=fb=fs=ImageFont.load_default()
    draw.rectangle([20,20,780,580],outline=(100,100,100),width=2)
    draw.rectangle([20,20,780,80],fill=(30,80,160))
    draw.text((30,28),"City Medical Centre - Prescription",fill=(255,255,255),font=ft)
    draw.text((30,58),"Dr. Anjali Sharma | MBBS, MD",fill=(200,220,255),font=fs)
    draw.line([20,80,780,80],fill=(100,100,100),width=1)
    rows=[("Patient Name :","Ravi Kumar"),("Age / Gender :","45 Years / Male"),("Date         :","12-Apr-2025"),("Diagnosis    :","Type 2 Diabetes with Hypertension")]
    y=95
    for lbl,val in rows:
        draw.text((40,y),lbl,fill=(80,80,80),font=fb)
        draw.text((230,y),val,fill=(10,10,10),font=fb)
        y+=32
    draw.line([40,230,760,230],fill=(180,180,180),width=1)
    draw.text((40,238),"Rx",fill=(30,80,160),font=ft)
    y=272
    meds=[("1.","Tab. Metformin 500mg","1-0-1 after meals","90 days"),("2.","Tab. Amlodipine 5mg","0-0-1 at bedtime","90 days"),("3.","Tab. Atorvastatin 10mg","0-0-1","60 days"),("4.","Tab. Aspirin 75mg","1-0-0 after breakfast","60 days")]
    for num,name,freq,dur in meds:
        draw.text((50,y),num,fill=(50,50,200),font=fb)
        draw.text((75,y),name,fill=(10,10,10),font=fb)
        draw.text((340,y),freq,fill=(60,60,60),font=fs)
        draw.text((590,y),dur,fill=(100,100,100),font=fs)
        y+=30
    draw.line([40,460,760,460],fill=(180,180,180),width=1)
    draw.text((40,468),"Lab: FBS 148 mg/dL  |  HbA1c 7.8%  |  BP 138/88 mmHg",fill=(60,60,60),font=fs)
    draw.text((40,492),"Notes: Lifestyle modification advised. Follow-up in 4 weeks.",fill=(60,60,60),font=fs)
    draw.text((520,540),"Signature: Dr. A. Sharma",fill=(30,80,160),font=fs)
    rnd=random.Random(42)
    for _ in range(400):
        x,y2=rnd.randint(0,W-1),rnd.randint(0,H-1)
        v=rnd.randint(200,240)
        img.putpixel((x,y2),(v,v,v))
    img.save(path)
    print(f"Sample image created: {path}")

make_sample()
