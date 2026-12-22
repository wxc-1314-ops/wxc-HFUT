import cv2,numpy as np
def install(p,owner):
    original=p.Mesh.observe
    def observe(mesh,img,t,draw=False):
        points=[]
        engine=mesh.impl
        class Tap:
            def process(self,x):
                result=engine.process(x)
                if result.multi_face_landmarks:
                    h,w=x.shape[:2]
                    points.extend((int(a.x*w),int(a.y*h)) for a in result.multi_face_landmarks[0].landmark)
                return result
        mesh.impl=Tap()
        try:
            on=owner.overlay and draw
            row,frame=original(mesh,img,t,draw=on)
            if not on and draw:
                from vision import rotate
                frame=rotate(img,mesh.angle or 0)
            if on and points:
                for group in [[109,10,338,336,9,107],[116,117,205,50],[345,346,425,280]]:
                    cv2.polylines(frame,[np.array([points[i] for i in group],np.int32)],True,(30,203,255),1,cv2.LINE_AA)
            return row,frame
        finally:mesh.impl=engine
    p.Mesh.observe=observe
    def restore():p.Mesh.observe=original
    return restore

