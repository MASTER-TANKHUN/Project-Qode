# Real-corpus filter audit

Deterministic samples from each rejection category, described by shape
rather than content. No file bodies appear here; `secret:*` and `pii:*`
samples additionally have repository and path withheld, because naming
them would republish the location of a live credential.

| Run property | Value |
|---|---|
| dataset | codeparrot/github-code @ b5661e6b |
| shards | `data/train-00000-of-01126.parquet` |
| files seen | 102,209 |
| files rejected | 41,351 |
| samples per reason | 6 |

## Rejection volume

| Reason | Files | % of seen | Bytes |
|---|---:|---:|---:|
| `license_incompatible` | 31,608 | 30.92% | 330,954,468 |
| `vendor_or_generated_dir` | 5,613 | 5.49% | 58,500,453 |
| `generated_marker` | 2,376 | 2.32% | 27,145,432 |
| `near_duplicate` | 1,351 | 1.32% | 15,781,957 |
| `non_ascii_heavy` | 452 | 0.44% | 3,338,806 |
| `too_small` | 452 | 0.44% | 9,595 |
| `repetitive_boilerplate` | 255 | 0.25% | 18,520,790 |
| `blob_dominated` | 181 | 0.18% | 1,742,297 |
| `minified` | 151 | 0.15% | 1,213,734 |
| `secret:assigned_credential` | 62 | 0.06% | 671,316 |
| `invalid_encoding` | 61 | 0.06% | 2,021,370 |
| `low_alnum` | 58 | 0.06% | 2,516,878 |
| `pii:credit_card` | 44 | 0.04% | 2,328,708 |
| `secret:google_api_key` | 24 | 0.02% | 280,986 |
| `secret:private_key_block` | 7 | 0.01% | 47,671 |
| `pii:us_ssn` | 7 | 0.01% | 775,051 |

## Samples

### `license_incompatible` — 31,608 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0-wHiTeHand-0/CTFs | `made_faqin2k18/heap/flag.py` | python | gpl-2.0 | 413 | 26 | 126 | 15 | 0.59 | 1.00 | 4.92 | 0.00 |
| 00-Evan/shattered-pixel-dungeon | `core/src/main/java/com/shatteredpixel/shatteredpixeldungeon/tiles/DungeonWallsTilemap.java` | java | gpl-3.0 | 3,780 | 102 | 128 | 36 | 0.67 | 0.81 | 5.27 | 0.00 |
| 00-Evan/shattered-pixel-dungeon-gdx | `core/src/com/shatteredpixel/shatteredpixeldungeon/items/weapon/missiles/darts/AdrenalineDart.java` | java | gpl-3.0 | 1,505 | 47 | 77 | 31 | 0.76 | 0.84 | 5.07 | 0.00 |
| 0000-bigtree/zabbix | `frontends/php/include/db.inc.php` | php | gpl-2.0 | 32,156 | 1,293 | 160 | 24 | 0.59 | 0.46 | 5.47 | 0.00 |
| 001100/turbo-meme | `keyboard_input.cpp` | cpp | gpl-2.0 | 1,977 | 75 | 75 | 25 | 0.57 | 0.79 | 4.79 | 0.00 |
| 007gzs/django_restframework_apiview | `example/example_app/models.py` | python | lgpl-3.0 | 925 | 27 | 107 | 33 | 0.71 | 1.00 | 4.87 | 0.00 |

### `vendor_or_generated_dir` — 5,613 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00marco/Scientific-Calculator-Midterm-project- | `Scientific-Calculator-Midterm-project-7/Calculator/Calculator/obj/Debug/App.g.i.cs` | csharp | apache-2.0 | 2,312 | 71 | 111 | 32 | 0.60 | 0.83 | 4.99 | 0.00 |
| 0rent/0rent | `orentapp/migrations/0017_product_step.py` | python | agpl-3.0 | 466 | 21 | 81 | 21 | 0.59 | 0.93 | 4.59 | 0.00 |
| 0vercl0k/rp | `src/third_party/beaengine/tests/0f3a25.py` | python | mit | 2,835 | 69 | 87 | 40 | 0.66 | 0.71 | 5.17 | 0.00 |
| 0x0mar/bluebox-ng | `external/dirscan-node/lib/url.js` | javascript | gpl-3.0 | 880 | 41 | 82 | 20 | 0.51 | 0.85 | 4.73 | 0.00 |
| 171121130/SWI | `venv/Lib/site-packages/openpyxl/cell/__init__.py` | python | mit | 149 | 6 | 38 | 24 | 0.79 | 1.00 | 4.68 | 0.00 |
| 1729org/Hadron | `HadronClient/dist/out-tsc/environments/environment.js` | javascript | mit | 560 | 9 | 95 | 61 | 0.76 | 0.89 | 4.63 | 0.00 |

### `generated_marker` — 2,376 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0x1mason/GribApi.NET | `src/GribApi.NET/Grib.Api/Interop/SWIG/SWIGTYPE_p_grib_fieldset.cs` | csharp | apache-2.0 | 1,080 | 28 | 129 | 38 | 0.64 | 0.81 | 4.93 | 0.00 |
| 10gen-labs/mongo-php-driver-prototype | `tests/bson-corpus/decimal128-7-parseError-052.phpt` | — | apache-2.0 | 495 | 21 | 101 | 23 | 0.71 | 0.94 | 5.51 | 0.00 |
| 151706061/MacroMedicalSystem | `ImageServer/Model/EntityBrokers/IServerRuleApplyTimeEnumBroker.gen.cs` | csharp | gpl-3.0 | 1,219 | 34 | 89 | 35 | 0.76 | 0.89 | 4.96 | 0.00 |
| 1995parham/Learning | `go/hello-ent/model/person_create.go` | go | gpl-2.0 | 7,144 | 272 | 110 | 25 | 0.65 | 0.61 | 5.05 | 0.00 |
| 23S163PR/docs | `Test/Test/Properties/Resources.Designer.cs` | csharp | cc0-1.0 | 2,767 | 72 | 170 | 37 | 0.60 | 0.65 | 4.60 | 0.02 |
| 4Quant/tensorflow | `tensorflow/g3doc/api_docs/python/state_ops.md` | markdown | apache-2.0 | 55,280 | 1,853 | 216 | 29 | 0.71 | 0.73 | 4.88 | 0.00 |

### `near_duplicate` — 1,351 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1iveowl/SocketLite | `src/main/CrossPlatform/SocketLite.net460/Properties/AssemblyInfo.cs` | csharp | mit | 1,405 | 37 | 84 | 37 | 0.75 | 0.97 | 5.01 | 0.00 |
| 44189483/baixingjin | `public/admin/css/plugins/jquery.chosen.css` | css | mit | 11,784 | 372 | 167 | 31 | 0.67 | 0.66 | 5.02 | 0.00 |
| 71D3R/datos | `solr-4.10.3/docs/solr-core/org/apache/solr/search/join/class-use/IgnoreAcceptDocsQuery.html` | html | mit | 5,065 | 132 | 162 | 37 | 0.58 | 0.60 | 5.17 | 0.01 |
| 7kbird/chrome | `sync/internal_api/public/base/model_type.h` | c | bsd-3-clause | 12,031 | 330 | 80 | 35 | 0.75 | 0.96 | 5.06 | 0.00 |
| ACRA/acra | `web/static/javadoc/5.4.0/org/acra/builder/package-summary.html` | html | apache-2.0 | 5,299 | 155 | 144 | 33 | 0.63 | 0.58 | 5.10 | 0.01 |
| AYankova/CSharp | `ConditionalStatements/06.TheBiggestOfFiveNumbers/Properties/AssemblyInfo.cs` | csharp | mit | 1,458 | 37 | 84 | 38 | 0.75 | 0.97 | 5.03 | 0.00 |

### `non_ascii_heavy` — 452 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0814jimmy/jenkins | `war/src/main/webapp/help/security/ldap/userSearchFilter_zh_TW.html` | html | mit | 698 | 14 | 84 | 26 | 0.66 | 0.82 | 6.20 | 0.00 |
| 0lidaxiang/0lidaxiang.github.io | `_posts/others/2016-12-11-some-points-for-internetWork.md` | markdown | mit | 4,691 | 26 | 622 | 70 | 0.88 | 0.88 | 8.17 | 0.28 |
| 12425/12425.github.io | `_posts/2015-10-18-ant-man.md` | markdown | bsd-3-clause | 4,557 | 51 | 162 | 35 | 0.73 | 0.97 | 7.73 | 0.06 |
| 1xuanyuan1/noval | `source/_posts/通天仙路 第四百八十四章 改朝换代？.md` | markdown | gpl-3.0 | 9,366 | 76 | 159 | 42 | 0.83 | 0.99 | 7.97 | 0.05 |
| 22377832/ccyswift | `ThtLittlePrince/ThtLittlePrince/chapter2/chapter2.html` | html | mit | 5,052 | 90 | 168 | 28 | 0.67 | 0.60 | 7.00 | 0.00 |
| 365zph/365zph.github.io | `_posts/2014-06-01-the-makings-of-a-great-logo.markdown` | markdown | mit | 5,794 | 90 | 330 | 33 | 0.82 | 0.98 | 7.13 | 0.22 |

### `too_small` — 452 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3dfxsoftware/cbss-addons | `duplicated_tasks/wizard/__init__.py` | python | gpl-2.0 | 30 | 2 | 29 | 14 | 0.87 | 1.00 | 4.06 | 0.00 |
| 9lms/test | `README.md` | markdown | gpl-3.0 | 24 | 3 | 16 | 7 | 0.75 | 1.00 | 3.54 | 0.00 |
| Aiwings/FNMNS_Formations | `README.md` | markdown | gpl-3.0 | 18 | 1 | 18 | 18 | 0.83 | 1.00 | 3.84 | 0.00 |
| Akashan/Carnaval_ | `README.md` | markdown | mit | 20 | 3 | 9 | 6 | 0.40 | 1.00 | 2.56 | 0.00 |
| AlessandroBuoscio/filmsocialnetwork | `README.md` | markdown | gpl-2.0 | 20 | 2 | 19 | 10 | 0.85 | 1.00 | 4.02 | 0.00 |
| AlexanderDenkMM/php-csl | `README.md` | markdown | unlicense | 9 | 1 | 9 | 9 | 0.67 | 1.00 | 2.95 | 0.00 |

### `repetitive_boilerplate` — 255 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 00wendi00/MyProject | `W_myeclipse/plugins/org.eclipse.birt.doc_2.5.2.me201003052220/birt/crosstab.17.8.html` | html | apache-2.0 | 39,347 | 759 | 431 | 51 | 0.55 | 0.21 | 4.73 | 0.00 |
| 111pontes/ydk-py | `cisco-ios-xr/ydk/models/cisco_ios_xr/Cisco_IOS_XR_infra_objmgr_cfg.py` | python | apache-2.0 | 90,489 | 2,588 | 307 | 34 | 0.42 | 0.30 | 3.99 | 0.02 |
| AECC-UPRRP/Encuesta-Naturales | `templates/index.html` | html | mit | 34,056 | 948 | 963 | 35 | 0.50 | 0.20 | 4.12 | 0.00 |
| ARM-software/armnn | `src/armnnOnnxParser/test/Flatten.cpp` | cpp | mit | 15,937 | 443 | 113 | 35 | 0.29 | 0.20 | 3.15 | 0.00 |
| AmadeusW/roslyn | `src/EditorFeatures/Test2/Rename/RenameTagProducerTests.vb` | — | apache-2.0 | 73,739 | 1,705 | 240 | 42 | 0.55 | 0.29 | 4.36 | 0.00 |
| Ammo283/roll20-character-sheets | `Star Wars FFG API-Compatible/FFG-SWRPG-CharacterSheet.html` | html | mit | 773,438 | 10,671 | 468 | 71 | 0.38 | 0.29 | 3.66 | 0.00 |

### `blob_dominated` — 181 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Antione7/Bonnezannonces | `app/cache/dev/annotations/a836c3d305b1227e6bd10720daf48054101972de$idReponse.cache.php` | php | mit | 394 | 1 | 394 | 394 | 0.64 | 1.00 | 4.97 | 0.33 |
| Asaf-S/jsdelivr | `files/amcharts/3.21.0/xy.js` | javascript | mit | 21,406 | 42 | 896 | 509 | 0.75 | 1.00 | 5.27 | 0.55 |
| BaisicaSAS/TestInventario | `app/cache/prod/annotations/d78150f5ac1d925930e8e941ff892c9bf07fdb14$txdocvendedor.cache.php` | php | mit | 273 | 1 | 273 | 273 | 0.64 | 1.00 | 4.85 | 0.33 |
| BobbieBel/cdnjs | `ajax/libs/yui/3.7.0pr1/datatype-date-format/lang/datatype-date-format_es-EC.js` | javascript | mit | 537 | 1 | 533 | 533 | 0.54 | 1.00 | 4.73 | 0.33 |
| Byteshift/TankMaze | `README.md` | markdown | mit | 113 | 2 | 112 | 56 | 0.78 | 1.00 | 4.56 | 1.00 |
| CarmeloRP93/Prueba | `app/cache/dev/annotations/895e9fd5257d4374e49f880ae3e8674f16c21b5c$idOrigen.cache.php` | php | mit | 265 | 1 | 265 | 265 | 0.63 | 1.00 | 4.79 | 0.33 |

### `minified` — 151 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10fish/WordPress | `wp-includes/js/jquery/ui/effect-transfer.min.js` | javascript | gpl-2.0 | 862 | 11 | 621 | 77 | 0.69 | 0.91 | 5.20 | 0.06 |
| AKSW/Sparqlify-Website | `www/www/js/skel-panels.min.js` | javascript | apache-2.0 | 16,451 | 34 | 648 | 483 | 0.70 | 1.00 | 5.25 | 0.43 |
| CityOfPhiladelphia/phila.gov | `wp/wp-includes/blocks/file/editor-rtl.min.css` | css | gpl-2.0 | 635 | 1 | 635 | 635 | 0.78 | 1.00 | 4.83 | 0.29 |
| ColumbusCollaboratory/electron-quick-start | `R-Portable-Win/library/base/html/which.min.html` | html | cc0-1.0 | 3,871 | 107 | 229 | 35 | 0.64 | 0.86 | 5.24 | 0.00 |
| DKMonster/Shoper | `Lesson39/assets/js/plugin/jquery.tinyMap.min.js` | javascript | mit | 16,478 | 34 | 543 | 484 | 0.70 | 1.00 | 5.26 | 0.47 |
| DaveB95/CS3012Website | `vendors/tinymce/plugins/insertdatetime/plugin.min.js` | javascript | gpl-2.0 | 2,505 | 38 | 775 | 65 | 0.50 | 0.89 | 4.72 | 0.00 |

### `secret:assigned_credential` — 62 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | html | mit | 17,096 | 810 | 396 | 20 | 0.53 | 0.78 | 4.79 | 0.00 |
| _withheld_ | _withheld_ | html | mit | 6,573 | 175 | 199 | 32 | 0.55 | 0.87 | 5.36 | 0.01 |
| _withheld_ | _withheld_ | markdown | mit | 14,595 | 455 | 169 | 31 | 0.60 | 0.71 | 4.73 | 0.00 |
| _withheld_ | _withheld_ | java | apache-2.0 | 17,630 | 434 | 154 | 40 | 0.52 | 0.51 | 4.35 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 1,201 | 46 | 109 | 25 | 0.65 | 0.75 | 5.24 | 0.01 |
| _withheld_ | _withheld_ | java | apache-2.0 | 7,785 | 161 | 124 | 47 | 0.76 | 1.00 | 5.31 | 0.00 |

### `invalid_encoding` — 61 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 000ubird/JikkenII | `src/com/jikken2/ConnectDB_PP.java` | java | mit | 2,503 | 119 | 77 | 20 | 0.68 | 0.82 | 5.15 | 0.00 |
| Anteoy/jottings | `src/main/java/com/anteoy/coreJava/reflect/BeanUtil.java` | java | apache-2.0 | 1,049 | 32 | 82 | 26 | 0.47 | 0.93 | 4.40 | 0.00 |
| Arquisoft/Trivial5a | `game/src/main/java/es/uniovi/asw/gui/util/form/validator/specific/TelephoneValidator.java` | java | gpl-2.0 | 507 | 19 | 73 | 26 | 0.78 | 0.85 | 4.83 | 0.00 |
| BPT-NH/jpbt | `jbpt-bpm/src/main/java/org/jbpt/pm/bpmn/IDocument.java` | java | gpl-3.0 | 447 | 32 | 50 | 13 | 0.64 | 0.64 | 4.86 | 0.00 |
| BeastModeON/revive-adserver | `lib/max/language/fa/default.lang.php` | php | gpl-2.0 | 33,188 | 621 | 150 | 42 | 0.69 | 0.98 | 5.69 | 0.00 |
| Betty-Hsieh/makemoney888 | `resource/js/backtop.js` | javascript | mit | 6,349 | 243 | 132 | 25 | 0.57 | 0.86 | 5.07 | 0.00 |

### `low_alnum` — 58 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2tvnow/tech_docs | `atom/shortcuts.md` | markdown | mit | 1,580 | 18 | 110 | 76 | 0.21 | 1.00 | 3.04 | 0.01 |
| ArnoVanDerVegt/wheel | `test/compiler/loop/testRepeat.js` | javascript | mit | 1,499 | 56 | 87 | 26 | 0.25 | 0.76 | 2.99 | 0.00 |
| Baldwin90/get_next_line | `libft/srcs/ft_strlen.c` | c | mit | 1,008 | 26 | 80 | 38 | 0.15 | 0.82 | 3.03 | 0.00 |
| BluePigeons/alltheunicode | `libs/rules/as/as-inscript2.js` | javascript | mit | 2,575 | 129 | 66 | 17 | 0.17 | 1.00 | 4.38 | 0.00 |
| CltKitakami/MyLib | `encoding/gbkToBig5Table.h` | c | mit | 168,931 | 1,513 | 80 | 79 | 0.18 | 1.00 | 4.81 | 0.00 |
| Darkstarxt/HDAR | `ele/hdar-code/example/New folder/RS/Idatastart/Diagnostics/Speck.h` | c | mit | 1,028 | 32 | 81 | 31 | 0.23 | 0.71 | 2.98 | 0.00 |

### `pii:credit_card` — 44 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | python | apache-2.0 | 126,641 | 3,576 | 100 | 34 | 0.61 | 0.48 | 4.75 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 2,937 | 64 | 112 | 45 | 0.66 | 0.82 | 4.95 | 0.01 |
| _withheld_ | _withheld_ | html | mit | 88,084 | 1,047 | 165 | 83 | 0.87 | 0.99 | 3.86 | 0.12 |
| _withheld_ | _withheld_ | php | mit | 385 | 17 | 58 | 22 | 0.50 | 0.86 | 4.35 | 0.00 |
| _withheld_ | _withheld_ | css | mit | 74,233 | 3,545 | 409 | 20 | 0.66 | 0.48 | 5.04 | 0.00 |
| _withheld_ | _withheld_ | scala | mit | 27,712 | 1,398 | 162 | 19 | 0.51 | 0.49 | 4.56 | 0.00 |

### `secret:google_api_key` — 24 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | javascript | mit | 88,580 | 2,014 | 975 | 43 | 0.48 | 0.65 | 4.72 | 0.00 |
| _withheld_ | _withheld_ | javascript | mit | 4,714 | 141 | 116 | 32 | 0.56 | 0.90 | 4.79 | 0.00 |
| _withheld_ | _withheld_ | html | mit | 16,106 | 343 | 767 | 46 | 0.61 | 0.64 | 4.74 | 0.00 |
| _withheld_ | _withheld_ | html | mit | 3,000 | 63 | 116 | 47 | 0.68 | 0.93 | 4.95 | 0.01 |
| _withheld_ | _withheld_ | html | mit | 1,476 | 47 | 102 | 30 | 0.53 | 0.80 | 4.71 | 0.01 |
| _withheld_ | _withheld_ | php | bsd-3-clause | 2,467 | 79 | 220 | 30 | 0.47 | 0.65 | 4.65 | 0.02 |

### `secret:private_key_block` — 7 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | ruby | apache-2.0 | 4,937 | 136 | 120 | 35 | 0.74 | 0.79 | 5.71 | 0.00 |
| _withheld_ | _withheld_ | python | mit | 7,105 | 173 | 116 | 40 | 0.59 | 0.88 | 4.77 | 0.00 |
| _withheld_ | _withheld_ | ruby | mit | 1,106 | 30 | 66 | 36 | 0.83 | 0.54 | 5.92 | 0.00 |
| _withheld_ | _withheld_ | markdown | apache-2.0 | 2,308 | 52 | 236 | 43 | 0.76 | 0.84 | 5.14 | 0.02 |
| _withheld_ | _withheld_ | java | apache-2.0 | 25,258 | 523 | 99 | 47 | 0.73 | 0.73 | 5.49 | 0.00 |
| _withheld_ | _withheld_ | php | bsd-3-clause | 4,625 | 111 | 162 | 41 | 0.79 | 0.75 | 5.75 | 0.00 |

### `pii:us_ssn` — 7 files

| repository | path | lang | license | bytes | lines | maxline | meanline | alnum | distinct | entropy | longtok |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| _withheld_ | _withheld_ | csharp | mit | 36,885 | 742 | 190 | 49 | 0.67 | 0.41 | 4.59 | 0.00 |
| _withheld_ | _withheld_ | ruby | mit | 33,779 | 1,482 | 85 | 22 | 0.55 | 0.35 | 4.15 | 0.00 |
| _withheld_ | _withheld_ | php | mit | 24,529 | 417 | 248 | 58 | 0.36 | 0.51 | 3.71 | 0.00 |
| _withheld_ | _withheld_ | html | apache-2.0 | 638,456 | 10,023 | 495 | 63 | 0.62 | 0.67 | 5.30 | 0.00 |
| _withheld_ | _withheld_ | sql | apache-2.0 | 12,665 | 236 | 190 | 53 | 0.70 | 0.52 | 5.48 | 0.02 |
| _withheld_ | _withheld_ | markdown | mit | 11,528 | 247 | 589 | 46 | 0.58 | 0.80 | 4.39 | 0.00 |
