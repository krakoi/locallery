# Test media

Shared library for checking Locallery by hand (see `.agents/skills/verify-ui/SKILL.md`). All photos are listed as CC0 1.0 on Wikimedia Commons. They were resized to at most 1280 pixels, stripped of metadata, and converted to AVIF. `animals/cat-clip.mp4` is a pan over `animals/tabby-cat`.

| File | Author | Source |
| --- | --- | --- |
| `animals/tabby-cat.avif` | Vyshnavi medicharla | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Cat_is_sitting_on_the_wall.jpg) |
| `animals/calico-cat.avif` | Jimis919 | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:My_calico_cat.jpg) |
| `food/meatball-noodle-soup.avif` | Bajinra | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bakso_Mie_Ayam_Indonesian_Meatball_and_Noodle_Soup.jpg) |
| `food/chicken-noodle-soup.avif` | Daderot | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Chicken_noodle_soup_with_carrots%2C_peas%2C_corn%2C_celery%2C_and_black_pepper_-_Massachusetts.jpg) |
| `places/beach-day.avif` | Ontheway Advice | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Michaels_Beach_%2833560117824%29.jpg) |
| `places/beach-sunset.avif` | Tassilo Mödl | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Norderney_Beach.jpg) |
| `places/city-night.avif` | The 989 | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Saginaw_Night_Skyline.jpg) |
| `steam-locomotive.avif` | Nils Öberg | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Steam_locomotive_CFF_763.193_in_Viseu_de_Sus%2C_Romania_2004.jpg) |
| `bicycle.avif` | Brbbl | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:G.Ginet_bicycle.jpg) |
| `sunflower.avif` | Pavel Fedorov | [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Sunflower_%28248058821%29.jpeg) |

Encoded with:

```sh
avifenc -c aom -s 0 -j 6 -d 10 -y 420 -a end-usage=q -a cq-level=33 -a tune=iq -a enable-dnl-denoising=0 -a denoise-noise-level=5 input.png output.avif
```
