# Real-corpus filter audit

Deterministic samples from each rejection category, described by shape
rather than content. No file bodies appear here; `secret:*` and `pii:*`
samples additionally have repository and path withheld, because naming
them would republish the location of a live credential.

| Run property | Value |
|---|---|
| dataset | codeparrot/github-code @ b5661e6b |
| shards | `data/train-00000-of-01126.parquet`, `data/train-00001-of-01126.parquet` |
| files seen | 204,418 |
| files rejected | 85,182 |
| samples per reason | 6 |

## Rejection volume

| Reason | Files | % of seen | Bytes |
|---|---:|---:|---:|
| `license_incompatible` | 65,838 | 32.21% | 683,709,393 |
| `vendor_or_generated_dir` | 11,145 | 5.45% | 117,304,174 |
| `generated_marker` | 4,895 | 2.39% | 53,008,507 |
| `near_duplicate` | 3,333 | 1.63% | 41,523,643 |
| `non_ascii_heavy` | 864 | 0.42% | 6,098,037 |
| `too_small` | 801 | 0.39% | 16,792 |
| `repetitive_boilerplate` | 482 | 0.24% | 36,961,300 |
| `blob_dominated` | 351 | 0.17% | 2,713,594 |
| `minified` | 283 | 0.14% | 3,163,654 |
| `invalid_encoding` | 133 | 0.07% | 3,974,712 |
| `secret:assigned_credential` | 132 | 0.06% | 1,409,455 |
| `low_alnum` | 96 | 0.05% | 4,689,417 |
| `pii:credit_card` | 89 | 0.04% | 4,302,616 |
| `secret:google_api_key` | 42 | 0.02% | 599,052 |
| `secret:private_key_block` | 16 | 0.01% | 398,776 |
| `pii:us_ssn` | 12 | 0.01% | 936,017 |
| `secret:aws_access_key` | 1 | 0.00% | 14,253 |
| `binary_or_corrupt` | 1 | 0.00% | 66,908 |
| `low_entropy` | 1 | 0.00% | 16,794 |

## Samples

### `license_incompatible` — 65,838 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-wHiTeHand-0/CTFs | `made_faqin2k18/heap/flag.py` | python | gpl-2.0 | 413 | 26 | 126 | 15 | 0.59 | 1.00 | 4.92 | 0.00 |
| 0-wiz-0/audacity | `src/effects/Contrast.cpp` | cpp | gpl-2.0 | 19,141 | 600 | 128 | 31 | 0.59 | 0.65 | 5.19 | 0.00 |
| 00-Evan/shattered-pixel-dungeon | `core/src/main/java/com/shatteredpixel/shatteredpixeldungeon/actors/mobs/GoldenMimic.java` | java | gpl-3.0 | 3,560 | 105 | 104 | 33 | 0.74 | 0.77 | 5.11 | 0.00 |
| 00-Evan/shattered-pixel-dungeon | `core/src/main/java/com/shatteredpixel/shatteredpixeldungeon/levels/rooms/standard/SewerPipeRoom.java` | java | gpl-3.0 | 8,446 | 294 | 101 | 28 | 0.63 | 0.77 | 5.08 | 0.00 |
| 00-Evan/shattered-pixel-dungeon | `core/src/main/java/com/shatteredpixel/shatteredpixeldungeon/tiles/DungeonWallsTilemap.java` | java | gpl-3.0 | 3,780 | 102 | 128 | 36 | 0.67 | 0.81 | 5.27 | 0.00 |
| 00-Evan/shattered-pixel-dungeon-gdx | `core/src/com/shatteredpixel/shatteredpixeldungeon/items/weapon/missiles/darts/AdrenalineDart.java` | java | gpl-3.0 | 1,505 | 47 | 77 | 31 | 0.76 | 0.84 | 5.07 | 0.00 |

### `vendor_or_generated_dir` — 11,145 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00marco/Scientific-Calculator-Midterm-project- | `Scientific-Calculator-Midterm-project-7/Calculator/Calculator/obj/Debug/App.g.i.cs` | csharp | apache-2.0 | 2,312 | 71 | 111 | 32 | 0.60 | 0.83 | 4.99 | 0.00 |
| 0111001101111010/open-health-inspection-app | `dist/production.js` | javascript | gpl-3.0 | 18,429 | 568 | 226 | 31 | 0.59 | 0.63 | 4.88 | 0.00 |
| 01org/intel-iot-services-orchestration-layer | `node_modules/hope-demo/startkit/thing_bundle/servo/rotate/start.js` | javascript | bsd-3-clause | 1,778 | 31 | 79 | 56 | 0.72 | 1.00 | 5.11 | 0.00 |
| 0359xiaodong/tess-two | `tess-two/external/tesseract-3.01/ccstruct/normalis.h` | c | apache-2.0 | 13,376 | 307 | 80 | 43 | 0.65 | 0.89 | 4.76 | 0.00 |
| 0rent/0rent | `orentapp/migrations/0017_product_step.py` | python | agpl-3.0 | 466 | 21 | 81 | 21 | 0.59 | 0.93 | 4.59 | 0.00 |
| 0vercl0k/rp | `src/third_party/beaengine/tests/0f3a25.py` | python | mit | 2,835 | 69 | 87 | 40 | 0.66 | 0.71 | 5.17 | 0.00 |

### `generated_marker` — 4,895 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0111001101111010/xtuple-java-utils | `src/main/java/com/xtuple/XtupleRestClient.java` | java | mit | 22,077 | 526 | 140 | 41 | 0.57 | 0.34 | 4.53 | 0.01 |
| 0marBonifacio/Escuela | `app/cache/dev_old/appDevUrlMatcher.php` | php | mit | 30,575 | 646 | 228 | 46 | 0.47 | 0.59 | 4.41 | 0.00 |
| 0x1mason/GribApi.NET | `src/GribApi.NET/Grib.Api/Interop/SWIG/SWIGTYPE_p_grib_fieldset.cs` | csharp | apache-2.0 | 1,080 | 28 | 129 | 38 | 0.64 | 0.81 | 4.93 | 0.00 |
| 10gen-labs/mongo-php-driver-prototype | `tests/bson-corpus/decimal128-7-parseError-052.phpt` | — | apache-2.0 | 495 | 21 | 101 | 23 | 0.71 | 0.94 | 5.51 | 0.00 |
| 12019/svn.gov.pt | `_src/eidmw/sdk/samples/exception/VB/Main.Designer.vb` | — | gpl-3.0 | 2,747 | 76 | 76 | 35 | 0.63 | 0.89 | 4.76 | 0.00 |
| 13732226055/codeBackup | `Ali/src/Didi/Maze_Main.java` | java | apache-2.0 | 3,040 | 107 | 68 | 21 | 0.63 | 0.90 | 6.16 | 0.00 |

### `near_duplicate` — 3,333 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0tone/mult | `controllers/SiteController.php` | php | bsd-3-clause | 2,376 | 100 | 107 | 23 | 0.44 | 0.66 | 4.27 | 0.00 |
| 0xkasun/security-tools | `src/org/zaproxy/zap/extension/revisit/resources/help_ko_KR/helpset_ko_KR.hs` | haskell | apache-2.0 | 969 | 39 | 146 | 24 | 0.64 | 0.82 | 4.97 | 0.00 |
| 1iveowl/SocketLite | `src/main/CrossPlatform/SocketLite.net460/Properties/AssemblyInfo.cs` | csharp | mit | 1,405 | 37 | 84 | 37 | 0.75 | 0.97 | 5.01 | 0.00 |
| 1mhere/YSC | `application/config/autoload.php` | php | mit | 4,085 | 136 | 77 | 29 | 0.48 | 0.50 | 4.34 | 0.00 |
| 1wheel/scraping | `epa-grants/research/raw/01684.html` | html | mit | 19,849 | 389 | 805 | 50 | 0.63 | 0.77 | 5.06 | 0.02 |
| 44189483/baixingjin | `public/admin/css/plugins/jquery.chosen.css` | css | mit | 11,784 | 372 | 167 | 31 | 0.67 | 0.66 | 5.02 | 0.00 |

### `non_ascii_heavy` — 864 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0814jimmy/jenkins | `war/src/main/webapp/help/security/ldap/userSearchFilter_zh_TW.html` | html | mit | 698 | 14 | 84 | 26 | 0.66 | 0.82 | 6.20 | 0.00 |
| 0lidaxiang/0lidaxiang.github.io | `_posts/others/2016-12-11-some-points-for-internetWork.md` | markdown | mit | 4,691 | 26 | 622 | 70 | 0.88 | 0.88 | 8.17 | 0.28 |
| 10bantei/10bantei.github.io | `_posts/2015/01/2015-01-10-minecraft-local-coop.md` | markdown | mit | 4,926 | 80 | 221 | 28 | 0.83 | 0.98 | 7.05 | 0.02 |
| 10share/10share.github.io | `_posts/2009-05-26-buddha_00254.md` | markdown | mit | 7,900 | 50 | 180 | 54 | 0.83 | 0.97 | 7.55 | 0.49 |
| 12425/12425.github.io | `_posts/2015-10-18-ant-man.md` | markdown | bsd-3-clause | 4,557 | 51 | 162 | 35 | 0.73 | 0.97 | 7.73 | 0.06 |
| 166yuan/166yuan.github.io | `_posts/2015-04-20-响应式页面布局.md` | markdown | mit | 3,546 | 91 | 129 | 23 | 0.72 | 0.93 | 6.68 | 0.01 |

### `too_small` — 801 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3dfxsoftware/cbss-addons | `duplicated_tasks/wizard/__init__.py` | python | gpl-2.0 | 30 | 2 | 29 | 14 | 0.87 | 1.00 | 4.06 | 0.00 |
| 3dfxsoftware/cbss-addons | `purchase_requisition_make_po/__init__.py` | python | gpl-2.0 | 28 | 2 | 27 | 14 | 0.89 | 1.00 | 3.92 | 0.00 |
| 954818696/FPSGame | `README.md` | markdown | mit | 9 | 1 | 9 | 9 | 0.78 | 1.00 | 3.17 | 0.00 |
| 9lms/test | `README.md` | markdown | gpl-3.0 | 24 | 3 | 16 | 7 | 0.75 | 1.00 | 3.54 | 0.00 |
| Abhi120695/Rentflees | `README.md` | markdown | unlicense | 11 | 1 | 11 | 11 | 0.82 | 1.00 | 3.03 | 0.00 |
| AdityaIyer23/My-Space | `README.md` | markdown | apache-2.0 | 24 | 3 | 12 | 7 | 0.75 | 1.00 | 3.97 | 0.00 |

### `repetitive_boilerplate` — 482 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00wendi00/MyProject | `W_myeclipse/plugins/org.eclipse.birt.doc_2.5.2.me201003052220/birt/crosstab.17.8.html` | html | apache-2.0 | 39,347 | 759 | 431 | 51 | 0.55 | 0.21 | 4.73 | 0.00 |
| 111pontes/ydk-py | `cisco-ios-xr/ydk/models/cisco_ios_xr/Cisco_IOS_XR_infra_objmgr_cfg.py` | python | apache-2.0 | 90,489 | 2,588 | 307 | 34 | 0.42 | 0.30 | 3.99 | 0.02 |
| AECC-UPRRP/Encuesta-Naturales | `templates/index.html` | html | mit | 34,056 | 948 | 963 | 35 | 0.50 | 0.20 | 4.12 | 0.00 |
| ARM-software/ComputeLibrary | `src/core/NEON/kernels/arm_gemm/kernels/a64_smallK_hybrid_u8u32_dot_6x4/generic.cpp` | cpp | mit | 285,071 | 4,591 | 310 | 61 | 0.41 | 0.13 | 4.11 | 0.00 |
| ARM-software/armnn | `src/armnnOnnxParser/test/Flatten.cpp` | cpp | mit | 15,937 | 443 | 113 | 35 | 0.29 | 0.20 | 3.15 | 0.00 |
| ASP-NET-Core-Boilerplate/Framework | `Tests/Boxed.AspNetCore.TagHelpers.Test/Twitter/Cards/TwitterCardPlayerTest.cs` | csharp | mit | 12,346 | 264 | 156 | 46 | 0.57 | 0.29 | 4.39 | 0.00 |

### `blob_dominated` — 351 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2bbb/bit_by_bit | `docs/search/variables_a.js` | javascript | mit | 1,311 | 10 | 294 | 130 | 0.74 | 1.00 | 5.10 | 0.60 |
| 6mandati6/6mandati6 | `tt.py` | python | apache-2.0 | 135 | 2 | 134 | 67 | 0.95 | 1.00 | 1.72 | 0.25 |
| 99xt/interns-portal | `web/src/assets/script/sjcl.js` | javascript | mit | 25,092 | 60 | 658 | 417 | 0.66 | 1.00 | 5.54 | 0.22 |
| Accela-Inc/Windows-SDK | `Doxygen/doc/latex/class_accela_1_1_windows_store_s_d_k_1_1_accela___windows_store_s_d_k___xaml_type_info_1_1_xaml_meta_data_provider.tex` | — | apache-2.0 | 2,746 | 27 | 441 | 101 | 0.71 | 0.86 | 5.11 | 0.22 |
| AdenKejawen/erp | `web/assets/app/module/Personal/view/grids/Experience.js` | javascript | mit | 276 | 1 | 276 | 276 | 0.82 | 1.00 | 4.60 | 1.00 |
| AdenKejawen/erp | `web/assets/extjs/src/menu/Separator.js` | javascript | mit | 296 | 1 | 296 | 296 | 0.79 | 1.00 | 4.92 | 0.50 |

### `minified` — 283 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10fish/WordPress | `wp-includes/js/jquery/ui/effect-transfer.min.js` | javascript | gpl-2.0 | 862 | 11 | 621 | 77 | 0.69 | 0.91 | 5.20 | 0.06 |
| AKSW/Sparqlify-Website | `www/www/js/skel-panels.min.js` | javascript | apache-2.0 | 16,451 | 34 | 648 | 483 | 0.70 | 1.00 | 5.25 | 0.43 |
| Asaf-S/jsdelivr | `files/blazecss/3.2.1/utilities.elevation.min.css` | css | mit | 287 | 1 | 287 | 287 | 0.61 | 1.00 | 4.84 | 0.00 |
| Asaf-S/jsdelivr | `files/kute.js/1.6.1/kute-jquery.min.js` | javascript | mit | 783 | 2 | 720 | 390 | 0.69 | 1.00 | 5.15 | 0.03 |
| CTres/jsdelivr | `files/free-jqgrid/4.9.1/js/jquery.jqgrid.min.js` | javascript | mit | 309,414 | 618 | 988 | 500 | 0.66 | 1.00 | 5.47 | 0.30 |
| CityOfPhiladelphia/phila.gov | `wp/wp-includes/blocks/file/editor-rtl.min.css` | css | gpl-2.0 | 635 | 1 | 635 | 635 | 0.78 | 1.00 | 4.83 | 0.29 |

### `invalid_encoding` — 133 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 000ubird/JikkenII | `src/com/jikken2/ConnectDB_PP.java` | java | mit | 2,503 | 119 | 77 | 20 | 0.68 | 0.82 | 5.15 | 0.00 |
| AchimHentschel/smarthome | `extensions/transform/org.eclipse.smarthome.transform.regex.test/src/test/java/org/eclipse/smarthome/transform/regex/internal/AbstractTransformationServiceTest.java` | java | epl-1.0 | 2,197 | 32 | 131 | 68 | 0.61 | 0.93 | 4.95 | 0.00 |
| Anteoy/jottings | `src/main/java/com/anteoy/coreJava/reflect/BeanUtil.java` | java | apache-2.0 | 1,049 | 32 | 82 | 26 | 0.47 | 0.93 | 4.40 | 0.00 |
| Arquisoft/Trivial5a | `game/src/main/java/es/uniovi/asw/gui/util/form/validator/specific/TelephoneValidator.java` | java | gpl-2.0 | 507 | 19 | 73 | 26 | 0.78 | 0.85 | 4.83 | 0.00 |
| BPT-NH/jpbt | `jbpt-bpm/src/main/java/org/jbpt/pm/bpmn/IDocument.java` | java | gpl-3.0 | 447 | 32 | 50 | 13 | 0.64 | 0.64 | 4.86 | 0.00 |
| BeastModeON/revive-adserver | `lib/max/language/fa/default.lang.php` | php | gpl-2.0 | 33,188 | 621 | 150 | 42 | 0.69 | 0.98 | 5.69 | 0.00 |

### `secret:assigned_credential` — 132 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | html | mit | 17,096 | 810 | 396 | 20 | 0.53 | 0.78 | 4.79 | 0.00 |
| _withheld_ | _withheld_ | python | mit | 4,732 | 107 | 145 | 43 | 0.58 | 0.80 | 4.53 | 0.01 |
| _withheld_ | _withheld_ | html | mit | 6,573 | 175 | 199 | 32 | 0.55 | 0.87 | 5.36 | 0.01 |
| _withheld_ | _withheld_ | markdown | mit | 14,595 | 455 | 169 | 31 | 0.60 | 0.71 | 4.73 | 0.00 |
| _withheld_ | _withheld_ | sql | apache-2.0 | 1,069 | 36 | 97 | 29 | 0.76 | 0.89 | 5.14 | 0.00 |
| _withheld_ | _withheld_ | java | apache-2.0 | 24,042 | 612 | 148 | 38 | 0.70 | 0.65 | 4.93 | 0.00 |

### `low_alnum` — 96 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2tvnow/tech_docs | `atom/shortcuts.md` | markdown | mit | 1,580 | 18 | 110 | 76 | 0.21 | 1.00 | 3.04 | 0.01 |
| ArnoVanDerVegt/wheel | `test/compiler/loop/testRepeat.js` | javascript | mit | 1,499 | 56 | 87 | 26 | 0.25 | 0.76 | 2.99 | 0.00 |
| Baldwin90/get_next_line | `libft/srcs/ft_strlen.c` | c | mit | 1,008 | 26 | 80 | 38 | 0.15 | 0.82 | 3.03 | 0.00 |
| BluePigeons/alltheunicode | `libs/rules/as/as-inscript2.js` | javascript | mit | 2,575 | 129 | 66 | 17 | 0.17 | 1.00 | 4.38 | 0.00 |
| CltKitakami/MyLib | `encoding/gbkToBig5Table.h` | c | mit | 168,931 | 1,513 | 80 | 79 | 0.18 | 1.00 | 4.81 | 0.00 |
| Darkstarxt/HDAR | `ele/hdar-code/example/New folder/RS/Idatastart/Diagnostics/Speck.h` | c | mit | 1,028 | 32 | 81 | 31 | 0.23 | 0.71 | 2.98 | 0.00 |

### `pii:credit_card` — 89 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | python | apache-2.0 | 126,641 | 3,576 | 100 | 34 | 0.61 | 0.48 | 4.75 | 0.00 |
| _withheld_ | _withheld_ | java | apache-2.0 | 37,677 | 634 | 130 | 58 | 0.75 | 0.58 | 5.28 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 2,937 | 64 | 112 | 45 | 0.66 | 0.82 | 4.95 | 0.01 |
| _withheld_ | _withheld_ | python | bsd-3-clause | 38,511 | 1,130 | 79 | 33 | 0.57 | 0.82 | 4.65 | 0.00 |
| _withheld_ | _withheld_ | php | mit | 15,175 | 479 | 138 | 31 | 0.59 | 0.68 | 4.77 | 0.00 |
| _withheld_ | _withheld_ | html | mit | 88,084 | 1,047 | 165 | 83 | 0.87 | 0.99 | 3.86 | 0.12 |

### `secret:google_api_key` — 42 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | html | unlicense | 4,304 | 141 | 120 | 30 | 0.58 | 0.43 | 4.85 | 0.01 |
| _withheld_ | _withheld_ | javascript | mit | 5,713 | 189 | 260 | 29 | 0.63 | 0.67 | 5.19 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 88,580 | 2,014 | 975 | 43 | 0.48 | 0.65 | 4.72 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 4,714 | 141 | 116 | 32 | 0.56 | 0.90 | 4.79 | 0.00 |
| _withheld_ | _withheld_ | html | mit | 8,170 | 168 | 419 | 48 | 0.66 | 0.80 | 4.81 | 0.01 |
| _withheld_ | _withheld_ | html | mit | 16,106 | 343 | 767 | 46 | 0.61 | 0.64 | 4.74 | 0.00 |

### `secret:private_key_block` — 16 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | ruby | apache-2.0 | 4,937 | 136 | 120 | 35 | 0.74 | 0.79 | 5.71 | 0.00 |
| _withheld_ | _withheld_ | python | mit | 7,105 | 173 | 116 | 40 | 0.59 | 0.88 | 4.77 | 0.00 |
| _withheld_ | _withheld_ | ruby | apache-2.0 | 4,886 | 116 | 118 | 41 | 0.68 | 0.73 | 4.99 | 0.00 |
| _withheld_ | _withheld_ | c | bsd-3-clause | 31,537 | 718 | 80 | 43 | 0.67 | 0.58 | 5.06 | 0.00 |
| _withheld_ | _withheld_ | python | apache-2.0 | 4,430 | 128 | 76 | 34 | 0.55 | 0.90 | 4.66 | 0.00 |
| _withheld_ | _withheld_ | python | mit | 32,408 | 946 | 153 | 33 | 0.58 | 0.64 | 4.60 | 0.00 |

### `pii:us_ssn` — 12 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | csharp | mit | 36,885 | 742 | 190 | 49 | 0.67 | 0.41 | 4.59 | 0.00 |
| _withheld_ | _withheld_ | html | apache-2.0 | 99,933 | 1,882 | 981 | 51 | 0.72 | 0.77 | 5.32 | 0.00 |
| _withheld_ | _withheld_ | java | apache-2.0 | 9,560 | 229 | 121 | 41 | 0.65 | 0.74 | 4.99 | 0.00 |
| _withheld_ | _withheld_ | ruby | mit | 33,779 | 1,482 | 85 | 22 | 0.55 | 0.35 | 4.15 | 0.00 |
| _withheld_ | _withheld_ | php | mit | 24,529 | 417 | 248 | 58 | 0.36 | 0.51 | 3.71 | 0.00 |
| _withheld_ | _withheld_ | ruby | bsd-3-clause | 3,864 | 122 | 149 | 31 | 0.64 | 0.56 | 4.76 | 0.00 |

### `secret:aws_access_key` — 1 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | php | mit | 14,253 | 380 | 252 | 37 | 0.43 | 0.64 | 4.34 | 0.00 |

### `binary_or_corrupt` — 1 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| datapythonista/datapythonista.github.io | `docs/new-pandas-doc/r_interface.html` | html | apache-2.0 | 66,908 | 726 | 952 | 91 | 0.69 | 0.81 | 4.93 | 0.00 |

### `low_entropy` — 1 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dnaextrim/django_adminlte_x | `adminlte/static/plugins/datatables/extensions/ColReorder/examples/predefined.html.py` | python | mit | 16,794 | 636 | 163 | 25 | 0.74 | 0.23 | 1.12 | 0.00 |

---

## Measured precision, not just volume

Sampling above shows *what* each filter rejected. These were then measured
directly over the whole rejected population by `scripts/audit_filter_precision.py`.
Nothing was tuned: the numbers below describe the filters exactly as they ran.

### `pii:credit_card` - 32.6% of rejections have a Luhn-valid match

| | Files | Individual matches |
|---|---:|---:|
| Rejected | 89 | 243 |
| Contains a Luhn-valid number | 29 | 71 |
| **Implied false positives** | **60** | **172** |

The shipped pattern accepts any 16-digit run with a card-like prefix and never
checks the checksum, so hashes, identifiers and digit-dense data trip it.

### `minified` - one rule is doing all the work, and it is the weaker one

| | Files |
|---|---:|
| Rejections | 283 |
| fired by filename rule | **283** |
| fired by line-length rule | **0** |
| filename rule on non-JS/CSS | 14 |

| Extension | Files |
|---|---:|
| `.js` | 217 |
| `.css` | 52 |
| `.html` | 14 |

Corpus-wide line lengths explain it. CodeParrot dropped files containing lines
over 1000 characters before publishing, and our content rule needs
`longest > 1000` **and** `mean > 200`:

| | Files |
|---|---:|
| Scanned | 204,418 |
| With any line > 1000 chars | **20** |
| With any line > 500 chars | 6,211 |
| Longest line observed | 14,077 |

So the content heuristic is **UNTESTED on this source, not validated** - it
cannot fire here. The filename rule is `".min." in filename`; R's documentation
page for the `which.min()` function is `which.min.html`.

### `non_ascii_heavy` - 0 of 864 show decode damage

| Dominant script | Files |
|---|---:|
| han | 404 |
| cyrillic | 165 |
| other letter | 149 |
| kana | 62 |
| hangul | 37 |
| arabic | 23 |
| other symbol | 15 |
| thai | 9 |

Files containing a replacement character: **0**.
Every rejection in this category is clean text in a non-Latin script. The
predicate sits inside `f_encoding`, next to NUL-byte and replacement-character
detection, so both its name and its position claim it detects corruption. It is
in fact a policy that discards all non-Latin-script documentation.

### `low_alnum` - 42 of 96 are decoration-heavy

Mean alphanumeric fraction across the category: **0.201**. Roughly half
are hand-written sources carrying large ASCII-art comment headers rather than
data tables - plausibly real code lost to a character-class threshold.

---

**No threshold was changed as a result of these measurements.** Changing a
filter after seeing its output would invalidate every number in the
reconnaissance report; the findings are handed forward instead.
