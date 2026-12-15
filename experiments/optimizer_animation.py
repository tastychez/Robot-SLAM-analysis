"""Animate the saved SLAM pose graph for a presentation

Run from the repo root
    uv run python -m experiments.optimizer_animation --speed 0.5

The robot motion is interpolated between recorded odometry poses
Loop edges appear when both endpoints exist, then batch Gauss-Newton runs
Only the playback is interpolated, the solver keyframes are real
"""
import argparse
from pathlib import Path

import numpy as np

from slam.geometry import wrap_angle
from slam.optimizer import optimize

BG = '#fffaf4'
ODOM = '#df7480'
LOOP = '#2c8e96'
INK = '#282b30'
GHOST = '#b8b5b1'
FPS = 15


def interpolate(a, b, t):
    # Interpolate angles across the shortest angular distance
    delta = b - a
    delta[..., 2] = wrap_angle(delta[..., 2])
    return a + t * delta


def optimization_history(graph):
    # Save the actual optimizer iterations
    history = [graph.poses().copy()]
    for _ in range(10):
        optimize(graph, iterations=1, anchor=0)
        current = graph.poses().copy()
        delta = current - history[-1]
        delta[:, 2] = wrap_angle(delta[:, 2])
        history.append(current)
        if np.linalg.norm(delta) < 1e-6:
            break
    return history


def spring_points(a, b, scale):
    # Short springs have fewer coils so they remain readable
    d = b - a
    length = np.linalg.norm(d)
    if length < 1e-9:
        return np.array([a, b]).T
    normal = np.array([-d[1], d[0]]) / length
    coils = max(2, min(12, round(length / scale * 30)))
    t = np.linspace(0, 1, coils * 20 + 1)
    envelope = np.minimum(1, np.minimum(t, 1-t) / .12)
    wave = np.sin(2*np.pi*coils*t) * envelope * min(scale*.009, length*.16)
    return a[:, None] + d[:, None]*t + normal[:, None]*wave


def make_frames(history, loops, drive_seconds):
    initial = history[0]
    n = len(initial)
    frames = []
    # Frame fields are pose array, number of visible vertices, robot pose,
    # active loop alpha values, and whether to show the original estimate
    def add(poses, visible, robot, alphas, ghost=False, count=1):
        frames.extend([(poses, visible, robot, alphas.copy(), ghost)] * count)

    alpha = np.zeros(len(loops))
    add(initial, 1, initial[0], alpha, count=FPS//2)
    steps = max(3, round(drive_seconds*FPS/max(1, n-1)))
    for j in range(1, n):
        # Drive continuously from the previous pose to the new pose
        for t in np.linspace(0, 1, steps+1)[1:-1]:
            add(initial, j, interpolate(initial[j-1], initial[j], t), alpha)
        # Reveal the new node and any newly available loop constraints
        new = [k for k, e in enumerate(loops) if max(e.i, e.j) == j]
        if new:
            for fade in (.3, .65, 1.):
                alpha[new] = fade
                add(initial, j+1, initial[j], alpha)
        else:
            add(initial, j+1, initial[j], alpha)
    add(initial, n, initial[-1], alpha, count=FPS)
    # Keep the first correction slow, then show subsequent real solver steps
    for i, (a, b) in enumerate(zip(history[:-1], history[1:])):
        delta = b-a
        delta[:, 2] = wrap_angle(delta[:, 2])
        if np.linalg.norm(delta) < 1e-6:
            continue
        count = 36 if i == 0 else 13 if i == 1 else 7
        for t in np.linspace(0, 1, count+1)[1:]:
            t = t*t*(3-2*t)
            p = interpolate(a, b, t)
            add(p, n, p[-1], alpha, ghost=True)
    add(history[-1], n, None, alpha, ghost=True, count=FPS*3)
    return frames


def render(graph, history, output, drive_seconds, speed=0.5):
    from PIL import Image, ImageDraw, ImageFont
    initial = history[0]
    odom = [e for e in graph.edges if e.kind == 'odom']
    loops = [e for e in graph.edges if e.kind != 'odom']
    frames = make_frames(history, loops, drive_seconds)
    all_xy = np.concatenate(history)[:, :2]
    scale = np.ptp(all_xy, axis=0).max()
    margin = max(.4, scale*.10)
    lo = all_xy.min(axis=0)-margin
    hi = all_xy.max(axis=0)+margin
    width, height, aa = 960, 560, 2
    px = min((width-48)/(hi[0]-lo[0]), (height-84)/(hi[1]-lo[1]))
    center = (lo+hi)/2
    origin = np.array([width/2, (height-48)/2])
    radius = max(.035, scale*.013)

    def pixel(p):
        x,y = (np.asarray(p)-center)*px
        return tuple(np.round((origin+[x,-y])*aa).astype(int))

    def line(draw, points, color, thickness):
        draw.line([pixel(p) for p in points], fill=color,
                  width=max(1,round(thickness*aa)), joint='curve')

    def circle(draw, p, r, fill, outline=None, thickness=1):
        x,y = pixel(p)
        rr = r*px*aa
        draw.ellipse((x-rr,y-rr,x+rr,y+rr),fill=fill,outline=outline,
                     width=max(1,round(thickness*aa)))

    def blend(color, alpha):
        from PIL import ImageColor
        return tuple(round(a*alpha+b*(1-alpha)) for a,b in zip(ImageColor.getrgb(color),ImageColor.getrgb(BG)))

    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 15*aa)
    except OSError:
        try:
            font = ImageFont.truetype('arial.ttf', 15*aa)
        except OSError:
            font = ImageFont.load_default(size=15*aa)
    # The color key is the only text in the animation
    legend = [('Odometry',ODOM),('Loop closure',LOOP),('Pose',INK),
              ('Fixed anchor',INK),('Original estimate',GHOST)]
    lengths = [draw_len+36*aa for draw_len in [font.getlength(label) for label,_ in legend]]
    gap = 15*aa
    start = (width*aa-sum(lengths)-gap*(len(legend)-1))/2

    def paint(frame):
        poses, visible, robot, alphas, ghost = frame
        image = Image.new('RGB',(width*aa,height*aa),BG)
        draw = ImageDraw.Draw(image)
        if ghost:
            for e in odom:
                a,b = initial[e.i,:2],initial[e.j,:2]
                count=max(1,int(np.linalg.norm(b-a)*px/12))
                for k in range(count):
                    line(draw,[a+(b-a)*k/count,a+(b-a)*(k+.55)/count],GHOST,1.4)
        for e in odom:
            if max(e.i,e.j)<visible:
                line(draw,poses[[e.i,e.j],:2],ODOM,3.0)
        if robot is not None and visible<len(poses):
            line(draw,[poses[visible-1,:2],robot[:2]],ODOM,3.0)
        for e,alpha in zip(loops,alphas):
            if alpha>0 and max(e.i,e.j)<visible:
                pts=spring_points(poses[e.i,:2],poses[e.j,:2],scale).T
                line(draw,pts,BG,4.8)
                line(draw,pts,blend(LOOP,alpha),2.5)
        for x,y,theta in poses[:visible]:
            p=np.array([x,y])
            line(draw,[p,p+radius*1.8*np.array([np.cos(theta),np.sin(theta)])],INK,1.6)
            circle(draw,p,radius*.72,INK,BG,1)
        circle(draw,poses[0,:2],radius*1.25,BG,INK,2)
        circle(draw,poses[0,:2],radius*.48,INK)
        if robot is not None:
            x,y,theta=robot
            c,s=np.cos(theta),np.sin(theta)
            rot=np.array([[c,-s],[s,c]])
            r=radius*1.5
            body=np.array([[1.45,0],[.55,.85],[-.95,.85],[-1.1,.55],[-1.1,-.55],[-.95,-.85],[.55,-.85]])
            pts=body@rot.T*r+[x,y]
            circle(draw,[x,y],r*1.75,blend(LOOP,.13))
            body_px=[pixel(p) for p in pts]
            draw.polygon(body_px,fill='white')
            draw.line(body_px+[body_px[0]],fill=INK,width=3*aa,joint='curve')
            circle(draw,[x,y],r*.29,LOOP)
            line(draw,[[x,y],np.array([.87,0])@rot.T*r+[x,y]],LOOP,1.7)
        # Draw the legend with matching line and spring symbols
        x=start
        y=(height-23)*aa
        for i,((label,color),length) in enumerate(zip(legend,lengths)):
            xx=x+14*aa
            if i==0:
                draw.line([(x,y),(x+27*aa,y)],fill=color,width=3*aa)
            elif i==1:
                pts=[(x+t*27*aa,y+3.3*aa*np.sin(t*6*np.pi)) for t in np.linspace(0,1,50)]
                draw.line(pts,fill=color,width=2*aa)
            elif i in (2,3):
                rr=4.8*aa if i==2 else 6*aa
                draw.ellipse((xx-rr,y-rr,xx+rr,y+rr),fill=color if i==2 else BG,outline=color,width=2*aa)
                if i==3:
                    draw.ellipse((xx-2*aa,y-2*aa,xx+2*aa,y+2*aa),fill=color)
            else:
                for k in range(3):
                    draw.line([(x+10*k*aa,y),(x+(10*k+6)*aa,y)],fill=color,width=2*aa)
            draw.text((x+36*aa,y),label,font=font,fill=INK,anchor='lm')
            x+=length+gap
        return image.resize((width,height),Image.Resampling.LANCZOS).quantize(colors=128)

    output.parent.mkdir(parents=True,exist_ok=True)
    # Reuse identical hold frames instead of rendering them again
    images=[]
    durations=[]
    last=None
    for frame in frames:
        if frame is last:
            durations[-1]+=1000/FPS
        else:
            images.append(paint(frame))
            durations.append(1000/FPS)
        last=frame
    images[0].save(output,save_all=True,append_images=images[1:],
                   duration=[round(round(d/10)/speed)*10 for d in durations],loop=0,optimize=False)
    print(f'Saved {output}')
    print(f'{len(initial)} poses, {len(odom)} odometry edges, {len(loops)} loop closures')
    print(f'Weighted error: {graph.total_error(initial):.6f} -> {graph.total_error(history[-1]):.6f}')
    print(f'Anchor unchanged: {np.allclose(initial[0],history[-1][0])}')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default='runs/sample')
    parser.add_argument('--loops',choices=['recorded','oracle'],default='recorded')
    parser.add_argument('--g2o',type=Path,help='Optional exported pose graph')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--drive-seconds',type=float,default=7)
    parser.add_argument('--speed', type=float, default=0.5, help='Playback speed: 0.5 = half speed, 1 = original')
    args=parser.parse_args()
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error('Playback speed must be positive and finite')
    if args.g2o:
        from slam.pose_graph import PoseGraph
        graph=PoseGraph.load_g2o(args.g2o)
    else:
        from slam.dataset import load_run
        graph=load_run(args.run).graph(loops=args.loops)
    if len(graph.nodes)<2 or not any(e.kind!='odom' for e in graph.edges):
        parser.error('A connected graph with loop closures is required')
    output=args.output or Path('results/optimizer_animation')/('optimizer_recorded.gif' if args.loops=='recorded' else 'optimizer_oracle.gif')
    if output.suffix.lower()!='.gif':
        parser.error('Output must end in .gif')
    render(graph,optimization_history(graph),output,args.drive_seconds,args.speed)


if __name__=='__main__':
    main()
