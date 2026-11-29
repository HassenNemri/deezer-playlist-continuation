"""Indices lexicaux interprétables. Les expressions sont propres à chaque langue."""
LANG_WORDS = {
    "en": "the a an and i you your yours me my we are is was this with in for to of it that have from do not",
    "fr": "le les une des je tu il nous vous est suis dans avec mon ton mes pas aux mais qui que pour ne ma et",
    "es": "el los las yo tú eres estoy estás mis tus del para pero por una que como cuando sin mi y con",
    "pt": "não eu você uma meu minha seu minha pra com são dos das que na no os mas quando em e",
    "de": "ich du der die das ist sind nicht ein eine mit und den dem wir mein mir dich auch auf",
    "it": "gli il che sei mio mia nella della per più io non con ma nel sono tu una si di",
    "nl": "ik het een niet jij mijn mij van zijn voor maar met je en wij dat als heb",
    "ru": "я ты что как это мне тебя мой мы но не на в и мне меня если когда всё",
}
THEMES = ['amour','rupture','tristesse','fête','solitude','colère','espoir','nostalgie','révolte','spiritualité','vie quotidienne']
MOODS = ['joyeux','triste','mélancolique','romantique','apaisé','en colère','festif','plein d’espoir']
# Une ligne par dimension, des variantes séparées par |, dans l’ordre ci-dessus.
THEME_BANK = {
'en': """love|in love|kiss|lover
break up|goodbye|left me|broken heart
tears|cry|crying|sorrow
party|dance floor|champagne|club
alone|lonely|loneliness|on my own
anger|rage|furious|hate
hope|believe|new beginning
remember|memories|used to|back then
rebel|resist|protest|rise up
god|pray|prayer|heaven
work|bus|rent|coffee|kitchen""",
'fr': """amour|je t aime|baiser|amoureux
rupture|adieu|tu es parti|séparation
larmes|pleure|chagrin|tristesse
fête|danser|soirée|champagne
seul|seule|solitude|sans personne
colère|rage|haine|furieux
espoir|espérance|croire|avenir
souvenir|souvenirs|autrefois|à l époque
révolte|résister|manifestation|rébellion
dieu|prière|prier|seigneur
travail|métro|loyer|café|cuisine""",
'es': """amor|te amo|beso|amar
adiós|ruptura|me dejaste
lágrimas|llorar|pena|tristeza
fiesta|bailar|discoteca
soledad|solo|sola
rabia|odio|furia
esperanza|creer|nuevo comienzo
recuerdo|recuerdos|antes
rebelión|resistir|protesta
dios|rezar|oración
trabajo|café|alquiler|cocina""",
'pt': """amor|te amo|beijo|amar
adeus|separação|me deixou
lágrimas|chorar|tristeza
festa|dançar|balada
solidão|sozinho|sozinha
raiva|ódio|fúria
esperança|acreditar|recomeçar
saudade|lembranças|antigamente
revolta|resistir|protesto
deus|oração|rezar
trabalho|café|aluguel|cozinha""",
'de': """liebe|lieben|kuss
abschied|trennung|verlassen
tränen|weinen|trauer
feiern|party|tanzen
allein|einsam|einsamkeit
wut|hass|zorn
hoffnung|glauben|neuanfang
erinnerung|damals|früher
aufstand|widerstand|protest
gott|beten|gebet
arbeit|kaffee|miete|küche""",
'it': """amore|ti amo|bacio
addio|separazione|lasciato
lacrime|piangere|tristezza
festa|ballare|discoteca
solitudine|solo|sola
rabbia|odio|furia
speranza|credere|ricominciare
ricordi|nostalgia|un tempo
rivolta|resistere|protesta
dio|pregare|preghiera
lavoro|caffè|affitto|cucina""",
'nl': """liefde|kus|ik hou van jou
afscheid|verlaten|uit elkaar
tranen|huilen|verdriet
feest|dansen|discotheek
eenzaam|alleen
woede|haat|boos
hoop|geloven
herinnering|vroeger
opstand|verzet
god|bidden|gebed
werk|koffie|huur|keuken""",
'ru': """любовь|люблю|поцелуй
прощай|расставание
слёзы|слезы|плакать|грусть
вечеринка|танцы|танцевать
одиноко|одиночество
злость|ненависть|ярость
надежда|верить
помню|воспоминания
протест|восстание
бог|молитва|молиться
работа|кофе|кухня"""}
MOOD_BANK = {
'en': """happy|joy|glad|smiling
sad|heartbroken|in tears|crying
miss you|longing|wistful
darling|hold me close|in love|kiss me
peaceful|at peace|calm|serene
furious|so mad|rage|hate you
celebrate|let s dance|party all night
hopeful|we can make it|better days""",
'fr': """heureux|heureuse|joie|je souris
triste|en larmes|accablé|je pleure
tu me manques|mélancolie|nostalgique
mon amour|je t aime|embrasse moi
apaisé|serein|en paix|calme
furieux|en colère|je te hais
on danse|faire la fête|célébrons
plein d espoir|ça ira|jours meilleurs""",
'es': """feliz|alegría|sonriendo
triste|llorando|destrozado
te extraño|añoranza
mi amor|bésame|te amo
en paz|tranquilo|sereno
furioso|te odio|enojado
a bailar|de fiesta|celebrar
hay esperanza|todo irá bien""",
'pt': """feliz|alegria|sorrindo
triste|chorando|desolado
saudade|sinto sua falta
meu amor|me beija|te amo
em paz|calmo|tranquilo
furioso|com raiva|te odeio
vamos dançar|celebrar|em festa
vai dar certo|dias melhores""",
'de': """glücklich|freude
traurig|ich weine
sehnsucht|vermisse dich
liebling|küss mich
friedlich|ruhig
wütend|zornig
wir feiern|lass uns tanzen
hoffnungsvoll|alles wird gut""",
'it': """felice|gioia
triste|sto piangendo
mi manchi|malinconia
amore mio|baciami
in pace|sereno
furioso|arrabbiato
festeggiamo|balliamo
andrà bene|pieno di speranza""",
'nl': """gelukkig|blij
verdrietig|ik huil
ik mis je|heimwee
schat|kus me
kalm|in vrede
woedend|razend
we vieren|we dansen
hoopvol|het komt goed""",
'ru': """радость|счастлив
грустно|я плачу
скучаю|тоска
любимая|обними меня
спокойно|покой
в ярости|ненавижу тебя
празднуем|танцуем
всё будет хорошо|есть надежда"""}
NEG = {'en':'not never neither no', 'fr':'pas jamais sans aucun', 'es':'no nunca sin',
       'pt':'não nunca sem','it':'non mai senza','de':'nicht nie kein keine ohne',
       'nl':'niet nooit geen zonder','ru':'не нет никогда без'}

