"""Compositional dialogue practice. Synthetic, not independent human dialogues.
Hold out complete topic families, so templates cannot leak the same topic.
"""
TOPICS=[
("a moon","a silver coin","a lamp in the sky"),
("a snail","a little house","a slow traveler"),
("a cloud","a soft pillow","a floating island"),
("a pencil","a tiny tree","a tool for drawing"),
("a river","a moving road","a home for fish"),
("a clock","a round face","a machine that counts"),
("a shoe","a boat for a foot","a place for toes"),
("a star","a distant light","a hole in the dark"),
("a mirror","a still pond","a picture that moves"),
("a leaf","a green boat","a small piece of a tree"),
("a spoon","a tiny shovel","a bowl on a stick"),
("a door","a wall that moves","a way into another room"),
("a seed","a sleeping plant","a tiny package"),
("a kite","a bird on a string","a toy for the wind"),
("a train","a long snake","a row of moving rooms"),
("a mushroom","a tiny umbrella","a strange little house"),
("a snowflake","a tiny star","a piece of ice"),
("a bell","a metal flower","a thing that rings"),
("a balloon","a floating ball","a bag full of air"),
("a candle","a little sun","a stick that gives light"),
("a feather","a soft leaf","a piece of a wing"),
("a shell","a stone with a home","a little empty room"),
("a wheel","a round foot","a thing that rolls"),
("a book","a pile of thoughts","a story with pages"),
("a bridge","a road in the air","a way across water"),
("a nest","a bowl of sticks","a bed for birds"),
("a boat","a floating room","a way across a lake"),
("a hat","a roof for a head","a thing to wear"),
("a lamp","a small sun","a light for a room"),
("a mountain","a giant stone","a very tall hill"),
("a bottle","a glass house","a place to keep water"),
("a spider","a tiny builder","an animal with eight legs"),
("a rainbow","a colored bridge","a band of light"),
("a key","a metal tooth","a tool that opens locks"),
("a drum","a noisy box","a thing to hit"),
("a frog","a green jumper","an animal that likes water"),
("a button","a tiny doorbell","a switch for a thought"),
("a window","a hole in a wall","a way to see outside"),
("a tunnel","a dark road","a hole through a hill"),
("a broom","a wooden tail","a tool for sweeping"),
("a pear","a green bell","a sweet fruit"),
("a ladder","a tall set of steps","a way to climb"),
("a crab","a walking stone","an animal with claws"),
("a planet","a huge ball","a world in space"),
("a basket","a woven room","a place to carry things"),
("a rug","a flat cloud","a cover for a floor"),
("a lantern","a trapped star","a light to carry"),
("a puddle","a tiny lake","a patch of rain"),
]
def build_corpus():
    train, val=[],[]
    def add(dst,h,r):
        dst.append({"history":h,"reply":r})
    for i,(thing,image,fact) in enumerate(TOPICS):
        dst=val if i%8==0 else train
        for q,y,n in [
            (f"Can you imagine {thing}?",f"I picture {image}. Does that sound right?",f"I can make up a picture of it anyway. Maybe it looks like {image}."),
            (f"I think {thing} looks like {image}.",f"It is fun to see one thing as another.",f"Perhaps that is a silly comparison. It is really more like {fact}."),
            (f"Should I write a story about {thing}?",f"Once there was {thing} that wanted to go on a journey. Where could it go?",f"All right. I will think about something else for now."),
            (f"Would {thing} fit in my box?",f"Then I could pretend it lives here with me.",f"I suppose my box is too small. I can still imagine it."),
            (f"Do you like my idea of {image}?",f"I think I will keep that idea for a while.",f"I still find it interesting, but we do not have to agree."),
            (f"Is {thing} really {image}?",f"That is a funny way of looking at it.",f"Of course not. It is more like {fact}."),
        ]:
            for event,reply in [("positive",y),("negative",n)]:
                first=["Box: "+q,"Input: "+event]
                add(dst,first,reply)
                nextq=f"I was thinking about {thing} again. Should I keep thinking about it?"
                for e,r in [("positive",f"I wonder what would happen if {thing} could talk."),("negative","I have had enough of that idea. Time to find a new one."),("idle",f"I can imagine {thing} without knowing what you think.")]:
                    add(dst,first+["Box: "+reply,"Input: idle","Box: "+nextq,"Input: "+e],r)
            add(dst,["Box: "+q,"Input: idle"],f"I do not know your answer. I am still thinking about {thing}.")
        for reply in [f"I just imagined {thing} floating in the dark.",f"Imagine a world where {thing} could tell a story.",f"I have been wondering what makes {thing} different from {image}."]:
            add(dst,["Input: idle"],reply)
    return train,val
