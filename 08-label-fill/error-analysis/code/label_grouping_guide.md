# Looking at labelled defects on PCB copper photos
Copper is the light/orange/pink area, base material is the dark/green area. The white bar at the bottom left of each tile is 10 photo pixels (photos are 226 px wide). The word after the number is the label's type:
short (a copper bridge joining two lines), spur (bump sticking out of a copper edge), spurious_copper (stray copper lying where there should be none), open (a break in a line), mousebite (nick or notch in a copper edge), conductor_foreign (stain, dirt or foreign matter on copper), base_foreign (foreign matter on the dark base), scratch (bright streaks on copper).

## Sheets I_*.jpg: one labelled box per tile (green corners)
For what is INSIDE the green corners, count separate pieces of that defect type.
- Pieces are separate only if clearly normal material (straight clean edge, clean copper, clean base) is visible between them. A ragged continuous stretch is 1 piece. One break in a line is 1 open even if crumbs lie in the gap. A bridge made of several strands joining the same two lines close together is separate only if clean base shows between strands.
Columns: no,pieces,gap_px,sure
- pieces: 0 (nothing of the type visible), 1, 2, 3, 4 (four or more)
- gap_px: only if pieces >= 2: length in photo pixels of the shortest stretch of normal material between neighbouring pieces, measured with the bar
- sure: y, or n if you could easily have answered differently

## Sheets P_*.jpg: two boxes of the same type, A green and B yellow
Columns: no,same_part,gap_px,normal_between,sure
- same_part: y if both defects are on the same piece of copper and, for spur and mousebite, on the same edge (same side of the same line); for short, if they join the same two pieces of copper; for open, if they are breaks in the same line; for base_foreign and spurious_copper, if they lie in the same open base area with no copper between. Otherwise n.
- gap_px: shortest distance in photo pixels between the visible defects themselves (not the box corners); 0 if they touch or run on as one
- normal_between: y if clearly normal material lies between them, n if the damage or stain runs on from one to the other
- sure: y or n

Judge only from the picture. Do not open any key or other csv, and do not guess what answer is wanted. One row per tile number.
