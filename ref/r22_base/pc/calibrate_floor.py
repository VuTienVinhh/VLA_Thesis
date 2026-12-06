"""Measure ground projection from three transverse floor marks in one stationary image."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from PIL import Image
from .floor_camera import CONFIG, FloorCamera
from .obstacle_pass import footprint, MARGIN


def click_rows(distances):
    import tkinter as tk
    from PIL import ImageTk
    with urlopen('http://127.0.0.1:8785/frame.jpg',timeout=4) as response:
        img=Image.open(BytesIO(response.read())).convert('RGB')
    if img.size!=(640,480):
        raise ValueError('Can anh camera goc 640 x 480.')
    win=tk.Tk()
    win.title('LightNav - hieu chuan mat san')
    label=tk.Label(win)
    label.pack()
    canvas=tk.Canvas(win,width=640,height=480,highlightthickness=0)
    canvas.pack()
    photo=ImageTk.PhotoImage(img)
    canvas.create_image(0,0,image=photo,anchor='nw')
    rows=[]
    def prompt():
        label.configure(text=f'Bam giua vach {distances[len(rows)]:g} cm, tren duong tam xe.')
    def pick(event):
        if abs(event.x-320)>60:
            label.configure(text='Chon phan vach trong hai duong giua anh.')
            return
        rows.append(event.y)
        if len(rows)==3:
            win.destroy()
        else:
            canvas.create_line(260,event.y,380,event.y,fill='yellow')
            prompt()
    for x in (260,380):
        canvas.create_line(x,0,x,480,fill='cyan',dash=(4,8))
    prompt()
    canvas.bind('<Button-1>',pick)
    win.mainloop()
    if len(rows)!=3:
        raise ValueError('Chua chon du ba vach.')
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cm',type=float,nargs=3,default=(15,40,80))
    parser.add_argument('--rows',type=float,nargs=3,help='Hang pixel cua ba vach tren anh goc 640x480')
    args=parser.parse_args()
    web=Path(__file__).resolve().parents[1]
    marks=list(zip(args.rows or click_rows(args.cm), args.cm))
    camera=FloorCamera()
    camera.configure(footprint(load_floor=False)[1]-MARGIN,marks)
    staged=None
    try:
        with NamedTemporaryFile('w',dir=web,encoding='utf8',delete=False) as f:
            staged=f.name
            json.dump({'marks':marks},f)
        os.replace(staged,web/CONFIG)
    finally:
        if staged:
            Path(staged).unlink(missing_ok=True)
    print('FLOOR_CALIBRATED',web/CONFIG)


if __name__=='__main__':
    main()
