"""Ground contact range along the chassis axis, optionally calibrated from bumper marks."""
import json
import math
from pathlib import Path

from .passage_geometry import CAMERA_FORWARD, FOCAL, GROUND_SCALE, HORIZON

CONFIG = 'floor_camera_r21.json'


class FloorCamera:
    def __init__(self):
        self.horizon, self.scale, self.bias = HORIZON, GROUND_SCALE, 0.
        self.half_length = .1325
        self.rows = ()

    def configure(self, half_length, marks=None):
        self.__init__()
        self.half_length = half_length
        if marks is None:
            return
        if len(marks)!=3:
            raise ValueError('Can 3 vach san o khoang cach khac nhau.')
        (v1,d1),(v2,d2),(v3,d3) = [(float(v)/4,float(cm)/100) for v,cm in marks]
        if (not all(math.isfinite(n) for n in (v1,v2,v3,d1,d2,d3))
                or not (109>v1>v2+2 and v2>v3+2 and v3>25)
                or not (.05<=d1<d2-.08 and d2<d3-.15 and d3<=2.)):
            raise ValueError('Thu tu vach sai hoac qua gan nhau. Chon vach gan truoc.')
        q = ((d2-d1)/(d3-d2))*((v2-v3)/(v1-v2))
        if not 0 < q < 1:
            raise ValueError('Vi tri vach khong phu hop phep chieu mat san.')
        horizon = (v3-q*v1)/(1-q)
        scale = (d2-d1)*(v1-horizon)*(v2-horizon)/(v1-v2)
        bias = d1-scale/(v1-horizon)+half_length-CAMERA_FORWARD
        if not -5<horizon<v3-2 or not 1.5<scale<65 or abs(bias)>.45:
            raise ValueError('Phep chieu khong hop ly. Kiem tra vach va don vi cm.')
        self.horizon,self.scale,self.bias=horizon,scale,bias
        self.rows=(v3,v1)

    def depth(self, row):
        return max(.06,min(2.5,self.scale/max(1.,row-self.horizon)+self.bias))

    def row(self, z):
        return self.horizon+self.scale/max(.025,z-self.bias)

    def calibrated_contact(self, row, col, radius, half_width):
        # Extrapolating a clipped foot under the deck can invent centimetres.
        if not self.rows or not self.rows[0]-1<=row<=self.rows[1]+2:
            return None
        def gap(r):
            z=self.depth(r)
            return math.hypot(max(0,z+CAMERA_FORWARD-self.half_length),
                              max(0,abs((80-col)*z/FOCAL)-half_width-radius))
        return gap(row), max(.018,abs(gap(row-1.5)-gap(row))+.01)


ground = FloorCamera()


def load_camera(web, half_length):
    path = Path(web)/CONFIG
    marks = json.loads(path.read_text('utf-8-sig'))['marks'] if path.is_file() else None
    ground.configure(half_length,marks)
