# Phase 8 Evaluation Media Sources, Licenses, and Attribution

All newly added Phase 8 media files under `data/evaluation/` were sourced from open-license repositories on Wikimedia Commons. Ground-truth bounding boxes and zone-entry annotations were created by direct manual visual inspection over coordinate grids—never generated from YOLO predictions.

## Newly Sourced Open-License Media

| Local File | Original Wikimedia Commons Title | Purpose | License | Author / Attribution | Source URL |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `data/evaluation/images/cows_eval.jpg` | `File:Two cows grazing in the Czech Republic.jpg` | Cow class detection & multi-cow image evaluation | Public Domain | Martin Vorel | https://commons.wikimedia.org/wiki/File%3ATwo_cows_grazing_in_the_Czech_Republic.jpg |
| `data/evaluation/videos/cat_laser_reentry.mp4` *(transcoded 960x540 MP4 @ ~15 FPS)* | `File:Cat playing with a laser pointer.webm` | Zone entry, sustained exit (>30 frames), and re-entry evaluation | CC BY-SA 3.0 | Clément Bucco-Lechat (`User:Pleclown`) | https://commons.wikimedia.org/wiki/File%3ACat_playing_with_a_laser_pointer.webm |
| `data/evaluation/videos/two_cats_crossing.mp4` *(first 220 frames, 640x480 MP4 @ ~17.5 FPS)* | `File:Larry the cat and Chloé playing (100111224612).webm` | Multiple animals crossing paths & partial occlusion tracking | CC BY 4.0 | `User:Trougnouf` | https://commons.wikimedia.org/wiki/File%3ALarry_the_cat_and_Chlo%C3%A9_playing_%28100111224612%29.webm |
| `data/evaluation/videos/tokyo_dogs_multi.mp4` *(transcoded 960x540 MP4 @ 15 FPS, 136 frames)* | `File:Pro dog walker - Tokyo - 2024 Nov 1.webm` | High-density crowded multi-dog stress test (FPS & detection stability) | CC BY-SA 4.0 | `User:Nesnad` | https://commons.wikimedia.org/wiki/File%3APro_dog_walker_-_Tokyo_-_2024_Nov_1.webm |

## Pre-Existing Project Sample Media Included in Evaluation

| Local File | Role in Phase 8 Evaluation |
| :--- | :--- |
| `data/images/dog_sample.jpg` | Single-animal detection (`dog`) |
| `data/images/cats_sample.jpg` | Multi-instance single-class detection (`cat` x2) |
| `data/images/cat_bird_sample.jpg` | Multi-class close-proximity detection (`cat`, `bird`) |
| `data/images/horses_sample.jpg` | Multi-animal herd / partial occlusion detection (`horse` x5) |
| `data/images/no_animals.jpg` | Negative control image (0 target animals; pedestrians & bus present) |
| `data/videos/multi_animals_sample.mp4` | Multi-class video tracking & dual-zone entry evaluation (`dog` + `cat` x2) |
| `data/videos/no_animals_sample.mp4` | Negative control video (0 target animals) |
