import matplotlib.pyplot as plt
from mplsoccer import VerticalPitch

pitch = VerticalPitch(pitch_color='#22312b', line_color='#c7d5cc', 
                      half=True, goal_type='box')

fig, ax = pitch.draw()
shooter = pitch.scatter(x=98.0, y=58.6,
                        ax=ax, label='Shooter',
                        marker='football', s=200)

pitch.lines(xstart=98.0, xend=120, 
            ystart=58.6, yend=40, 
            comet=True, color='#cb5a4c', 
            ax=ax, lw=1.0)

pitch.goal_angle(x=98.0, y=58.6, ax=ax,
                 alpha=0.2, color='#cb5a4c')
plt.show()