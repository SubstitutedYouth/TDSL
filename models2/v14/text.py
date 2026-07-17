spoof_templates = [
    'This is a photo of a spoof face',
    'This is a photo of an attack face',
    'This is a photo of a fake face',
    'This is a photo of a non-real face',
    'This is a photo of a counterfeit face',
    'This is a photo of a printed spoof face',
    'This is a photo of an adversarial patch face',
    'This is a photo of a wearable adversarial sticker face',
    'This is a photo of a printed adversarial image face',
    'This is a photo of a physical impersonation attack face',
    'This is a photo of an adversarial perturbation face',
    'This is a photo of an adversarial makeup face',
    'This is a photo of a facial attribute modification face',
    'This is a photo of an adversarial face image',
    'This is a photo of a physical-world printed attack face',
    'This is a photo of a synthetic image face',
    'This is a photo of an adversarial face mask',
    'This is a photo of a semantic adversarial attack face',
    'This is an example of a spoof face',
    'This is an example of an attack face',
    'This is not a real face',
    'This is how a spoof face looks like',
    'a photo of a spoof face',
    'a printout shown to be a spoof face',
]

real_templates = [
    'This is a photo of a real face',
    'This is a photo of an authentic face',
    'This is a photo of a vital face',
    'This is a photo of a biometric face',
    'This is a photo of a genuine face',
    'This is a photo of an alive face',
    'This is a photo of a real-time face',
    'This is a photo of a vivacious face',
    'This is a photo of a veritable face',
    'This is a photo of a valid face',
    'This is a photo of an actual face',
    'This is a photo of an existent face',
    'This is a photo of a true face',
    'This is a photo of a legitimate face',
    'This is a photo of a natural face',
    'This is a photo of an unfeigned face',
    'This is a photo of an unimpeachable face',
    'This is a photo of a credible face'
    'This is an example of a real face',
    'This is a bonafide face',
    'This is a real face',
    'This is how a real face looks like',
    'a photo of a real face',
    'This is not a spoof face',
]

attack_descriptions = [
    # Spoof Face & External Attacks (General)
    "A spoofed face artifact: exhibits unnatural RGB texture, flat or inconsistent depth, and no living IR thermal pattern.",
    "An external spoofing medium: introduces a foreign material layer that disrupts biometric consistency across modalities.",

    # Attack Categories (3-8)
    "An internal body modification: alters appearance locally, creating mismatches between modified RGB and underlying depth/IR.",
    "A presentation media attack: the face is displayed through a secondary screen or surface, flattening depth and adding screen glare in RGB.",
    "A physical disguise attack: worn accessories create unnatural occlusions and hard edges in both RGB and depth imagery.",
    "A partial occlusion attack: blocks facial regions, causing data loss and abrupt depth discontinuities in those areas.",
    "An appearance modification: alters surface properties in RGB, but the underlying 3D face geometry and thermal properties remain detectable.",

    # Core Attack Types (9-11)
    "A paper print attack: flat in depth, shows paper grain and ink dots in RGB, and is thermally cold in IR.",
    "A digital replay attack: source is a display, introducing pixel grid, moire patterns in RGB, and a perfectly flat depth map.",
    "A wearable mask attack: a full 3D shell with artificial skin texture in RGB, rigid depth surface, and insulating thermal properties in IR.",

    # Specific Attack Subtypes (12-43)
    # 假头、饰品、局部遮挡
    "A fake head mannequin: complete but static 3D form, lacking micro-details in RGB and any vital heat signature in IR.",
    "An accessory disguise: adds non-facial objects (e.g., hats, glasses) that create unnatural silhouettes and depth occlusions.",
    "An eyeglasses occlusion: creates reflections in RGB and specular highlights, while blocking or distorting depth and IR data for the eyes.",
    "A cut-paper occlusion: a flat paper patch attached to the face, creating a sharp depth discontinuity and unnatural RGB texture.",
    "A 'funny eye' occlusion: uses cartoonish props that severely disrupt the continuity and semantic meaning of facial regions across all modalities.",

    # 化妆与纹身
    "A cosmetic makeup attack: alters color and texture in RGB, but the fundamental 3D facial geometry and thermal map are unaltered.",
    "A facial tattoo attack: adds ink patterns visible in RGB, which do not change the underlying skin's depth profile or thermal radiation.",

    # 打印攻击细分
    "A flat print attack: a 2D paper sheet, completely flat in depth, with no thermal presence.",
    "A wrapped print attack: a 2D print curved around an object, resulting in a simple, non-facial depth shape and distorted RGB texture.",
    "A cut-out print attack: an incomplete 2D facial print, missing surrounding context, leading to an incomplete and flat depth map.",
    "An inkjet print attack: shows visible dye-based ink droplets on paper under close RGB inspection, ambient temperature in IR.",
    "A laserjet print attack: exhibits toner fusing gloss on paper in RGB, ambient temperature in IR.",

    # 重放攻击细分 (设备)
    "A tablet replay attack: face shown on a tablet LCD/OLED screen, with glass surface reflections in RGB and a flat, rectangular depth profile.",
    "A smartphone replay attack: a small-scale digital replay, with visible pixel structure and a cold, flat glass surface.",
    "A computer monitor replay: a large digital replay, potentially with screen refresh artifacts in RGB and a uniform large flat plane in depth.",
    "A laptop replay attack: similar to monitor, with added heat emission from the device chassis potentially visible in IR around the face area.",

    # 面具与道具
    "A flexible mask attack: made of silicone or latex, showing elastic deformation but lacking fine skin details and natural IR emission.",
    "A rigid mask attack: made of hard materials like resin or plastic, completely immobile with a glossy or painted RGB surface.",
    "A paper glasses attack: a lightweight prop made of paper or cardstock, creating very thin, geometrically simple occlusions.",

    # 假发
    "A wig attack: synthetic or real hair not growing from the scalp, creating an anomalous hairline texture in RGB and possibly abnormal depth volume.",

    # 化妆细分
    "A beauty makeup attack: enhances or standardizes appearance in RGB without masking the live skin's dynamic thermal and 3D properties.",
    "An impersonation makeup attack: aims to mimic another person's RGB appearance, constrained by the wearer's immutable bone structure in depth.",
    "An obfuscation makeup attack: uses extreme colors/patterns to disrupt automated RGB analysis, while depth and IR data remain valid biometric signals.",

    # 面具材料细分 (核心：材料决定模态特征)
    "A silicone flexible mask attack: high elasticity, skin-like sheen in RGB, retains heat and blocks true facial IR emission.",
    "A hard resin rigid mask attack: heavy, immobile, with a perfectly smooth and often shiny surface that reflects light unnaturally in RGB.",
    "A paper rigid mask attack: lightweight and opaque, shows paper fiber texture in RGB and provides no thermal insulation.",
    "A cut-paper rigid mask attack: a crude assembly of flat paper pieces, creating a fragmented, angular, and non-anatomical depth map.",
    "A plastic rigid mask attack: lightweight, often with molded features, shows uniform plastic texture and color in RGB.",
    "A mannequin rigid mask attack: a generic, idealized human head form with glossy paint, lacking any personalized facial details in all modalities.",
    "A transparent rigid mask attack: a see-through plastic shell that superimposes an additional layer over the real face, distorting all modalities.",
    "A plaster rigid mask attack: heavy, matte-finish, effectively blocks all genuine facial thermal radiation and has a coarse RGB texture.",
    "A latex rigid mask attack: thin, stretchable, can mimic skin folds but produces a uniform, non-perspiring thermal signature in IR."
]

real_descriptions = [
    "A living human face with natural skin texture, continuous depth contours, and uniform thermal signatures in IR.",
    "Authentic face showing subtle micro-movements, organic depth gradients, and biologically plausible heat patterns.",
    "Genuine biometric sample: RGB shows sub-surface scattering, depth map is smoothly continuous, IR reflects blood flow.",
    "Live human tissue: exhibits spontaneous physiological dynamics, a coherent 3D structure, and endogenous thermal emission."
]

real_descriptions_2 = [
    "A living human face with natural skin texture, continuous depth contours, and uniform thermal signatures in IR.",
    "Authentic face showing subtle micro-movements, organic depth gradients, and biologically plausible heat patterns.",
    "Genuine biometric sample: RGB shows sub-surface scattering, depth map is smoothly continuous, IR reflects blood flow.",
    "Live human tissue: exhibits spontaneous physiological dynamics, a coherent 3D structure, and endogenous thermal emission.",
    "A live human face with dynamic micro-expressions, yielding time-varying features in RGB and depth, while IR captures heart-induced thermal fluctuations.",
    "Genuine face characterized by natural skin reflectance properties, including subsurface scattering and oil-induced specularities, alongside a continuous 3D mesh and warm IR signature.",
    "Biologically active face: shows involuntary movements like pulse-induced skin vibrations, with depth contours consistent with musculoskeletal structure and IR emissions correlating with blood perfusion.",
    "Authentic live capture: RGB imagery reveals fine details such as pores and peach fuzz, depth sensing indicates soft tissue compliance, and IR thermography displays a symmetrical heat pattern.",
    # "Human face in vivo: exhibits physiological liveness cues such as spontaneous smiling or eye blinking, resulting in multimodal consistency and natural artifact absence.",
    "Real facial biometrics: presents a holistic integration of RGB texture with underlying depth geometry and thermal radiation, all conforming to biological norms.",
    "Living face with natural skin elasticity: RGB shows subtle deformation from facial movements, depth maps capture smooth curvature, and IR indicates metabolic heat production.",
    "Authentic human subject: displays real-time physiological responses like pupillary dilation and skin blush, with coherent data across RGB, depth, and IR modalities.",
    "Live facial scan: exhibits natural textural variations from skin pores and wrinkles in RGB, anatomically accurate depth gradients, and IR signatures reflecting cardiovascular activity."
]
