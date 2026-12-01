------------------------------- MODULE AEGIS -------------------------------
EXTENDS Naturals, FiniteSets

CONSTANT ReleaseOnExpiry
ASSUME ReleaseOnExpiry \in BOOLEAN

Agents == {"A", "B"}
Zones == {"Z1", "Z2"}
MaxGen == Cardinality(Agents)   \* One request per agent in this finite run.
None == "none"
NoToken == [zone |-> None, gen |-> 0]
Token(z, g) == [zone |-> z, gen |-> g]
Ack(a, z, g, c) == [agent |-> a, zone |-> z, gen |-> g, copy |-> c]

(* --algorithm Lease
variables
    pos     = [a \in Agents |-> "before_line"],
    req     = [a \in Agents |-> None],
    token   = [a \in Agents |-> NoToken],
    phase   = [z \in Zones |-> "FREE"],
    holder  = [z \in Zones |-> None],
    gen     = [z \in Zones |-> 0],
    expired = [z \in Zones |-> FALSE],
    pending = {};

process Client \in Agents
begin
Request:
    with z \in Zones do req[self] := z; end with;
Grant:
    with z = req[self] do
        await phase[z] = "FREE" /\ gen[z] < MaxGen;
        token[self] := Token(z, gen[z] + 1);
        gen[z] := gen[z] + 1;
        phase[z] := "RESERVED";
        holder[z] := self;
        expired[z] := FALSE;
    end with;
Cross:
    if token[self] = NoToken then
        goto Done;              \* Revoked on the safe side of the line.
    else
        with z = req[self] do
            await pos[self] = "before_line" /\ phase[z] = "RESERVED"
                  /\ holder[z] = self /\ ~expired[z]
                  /\ token[self] = Token(z, gen[z]);
            pos[self] := "in_zone";
            phase[z] := "OCCUPIED";
        end with;
        goto Leave;
    end if;
Leave:
    \* Rear of the chassis clears the zone. The arbiter has not heard yet.
    with z = req[self], g = token[self].gen do
        pos[self] := "exited";
        pending := pending \cup {Ack(self, z, g, c) : c \in {1, 2}};
        token[self] := NoToken;
    end with;
end process;

process Timer \in Zones
begin
Expire:
    await phase[self] # "FREE" /\ ~expired[self];
    if phase[self] = "RESERVED" then
        await pos[holder[self]] = "before_line";
        expired[self] := TRUE;
        token[holder[self]] := NoToken;
        goto Reclaim;
    else
        if ReleaseOnExpiry then
            \* Fault injection: forget the occupied lease, leave pos untouched.
            phase[self] := "FREE";
            holder[self] := None;
            expired[self] := FALSE;
        else
            expired[self] := TRUE;
        end if;
        goto Expire;
    end if;
Reclaim:
    await phase[self] = "RESERVED" /\ expired[self]
          /\ pos[holder[self]] = "before_line" /\ token[holder[self]] = NoToken;
    phase[self] := "FREE";
    holder[self] := None;
    expired[self] := FALSE;
    goto Expire;
end process;

process Network = "network"
begin
Deliver:
    with m \in pending do
        pending := pending \ {m};
        if phase[m.zone] = "OCCUPIED" /\ holder[m.zone] = m.agent
           /\ gen[m.zone] = m.gen then
            phase[m.zone] := "FREE";
            holder[m.zone] := None;
            expired[m.zone] := FALSE;
        end if;
    end with;
    goto Deliver;
end process;

end algorithm; *)
\* BEGIN TRANSLATION
VARIABLES pos, req, token, phase, holder, gen, expired, pending, pc

vars == << pos, req, token, phase, holder, gen, expired, pending, pc >>

ProcSet == (Agents) \cup (Zones) \cup {"network"}

Init == (* Global variables *)
        /\ pos = [a \in Agents |-> "before_line"]
        /\ req = [a \in Agents |-> None]
        /\ token = [a \in Agents |-> NoToken]
        /\ phase = [z \in Zones |-> "FREE"]
        /\ holder = [z \in Zones |-> None]
        /\ gen = [z \in Zones |-> 0]
        /\ expired = [z \in Zones |-> FALSE]
        /\ pending = {}
        /\ pc = [self \in ProcSet |-> CASE self \in Agents -> "Request"
                                        [] self \in Zones -> "Expire"
                                        [] self = "network" -> "Deliver"]

Request(self) == /\ pc[self] = "Request"
                 /\ \E z \in Zones:
                      req' = [req EXCEPT ![self] = z]
                 /\ pc' = [pc EXCEPT ![self] = "Grant"]
                 /\ UNCHANGED << pos, token, phase, holder, gen, expired, 
                                 pending >>

Grant(self) == /\ pc[self] = "Grant"
               /\ LET z == req[self] IN
                    /\ phase[z] = "FREE" /\ gen[z] < MaxGen
                    /\ token' = [token EXCEPT ![self] = Token(z, gen[z] + 1)]
                    /\ gen' = [gen EXCEPT ![z] = gen[z] + 1]
                    /\ phase' = [phase EXCEPT ![z] = "RESERVED"]
                    /\ holder' = [holder EXCEPT ![z] = self]
                    /\ expired' = [expired EXCEPT ![z] = FALSE]
               /\ pc' = [pc EXCEPT ![self] = "Cross"]
               /\ UNCHANGED << pos, req, pending >>

Cross(self) == /\ pc[self] = "Cross"
               /\ IF token[self] = NoToken
                     THEN /\ pc' = [pc EXCEPT ![self] = "Done"]
                          /\ UNCHANGED << pos, phase >>
                     ELSE /\ LET z == req[self] IN
                               /\ pos[self] = "before_line" /\ phase[z] = "RESERVED"
                                  /\ holder[z] = self /\ ~expired[z]
                                  /\ token[self] = Token(z, gen[z])
                               /\ pos' = [pos EXCEPT ![self] = "in_zone"]
                               /\ phase' = [phase EXCEPT ![z] = "OCCUPIED"]
                          /\ pc' = [pc EXCEPT ![self] = "Leave"]
               /\ UNCHANGED << req, token, holder, gen, expired, pending >>

Leave(self) == /\ pc[self] = "Leave"
               /\ LET z == req[self] IN
                    LET g == token[self].gen IN
                      /\ pos' = [pos EXCEPT ![self] = "exited"]
                      /\ pending' = (pending \cup {Ack(self, z, g, c) : c \in {1, 2}})
                      /\ token' = [token EXCEPT ![self] = NoToken]
               /\ pc' = [pc EXCEPT ![self] = "Done"]
               /\ UNCHANGED << req, phase, holder, gen, expired >>

Client(self) == Request(self) \/ Grant(self) \/ Cross(self) \/ Leave(self)

Expire(self) == /\ pc[self] = "Expire"
                /\ phase[self] # "FREE" /\ ~expired[self]
                /\ IF phase[self] = "RESERVED"
                      THEN /\ pos[holder[self]] = "before_line"
                           /\ expired' = [expired EXCEPT ![self] = TRUE]
                           /\ token' = [token EXCEPT ![holder[self]] = NoToken]
                           /\ pc' = [pc EXCEPT ![self] = "Reclaim"]
                           /\ UNCHANGED << phase, holder >>
                      ELSE /\ IF ReleaseOnExpiry
                                 THEN /\ phase' = [phase EXCEPT ![self] = "FREE"]
                                      /\ holder' = [holder EXCEPT ![self] = None]
                                      /\ expired' = [expired EXCEPT ![self] = FALSE]
                                 ELSE /\ expired' = [expired EXCEPT ![self] = TRUE]
                                      /\ UNCHANGED << phase, holder >>
                           /\ pc' = [pc EXCEPT ![self] = "Expire"]
                           /\ token' = token
                /\ UNCHANGED << pos, req, gen, pending >>

Reclaim(self) == /\ pc[self] = "Reclaim"
                 /\ phase[self] = "RESERVED" /\ expired[self]
                    /\ pos[holder[self]] = "before_line" /\ token[holder[self]] = NoToken
                 /\ phase' = [phase EXCEPT ![self] = "FREE"]
                 /\ holder' = [holder EXCEPT ![self] = None]
                 /\ expired' = [expired EXCEPT ![self] = FALSE]
                 /\ pc' = [pc EXCEPT ![self] = "Expire"]
                 /\ UNCHANGED << pos, req, token, gen, pending >>

Timer(self) == Expire(self) \/ Reclaim(self)

Deliver == /\ pc["network"] = "Deliver"
           /\ \E m \in pending:
                /\ pending' = pending \ {m}
                /\ IF phase[m.zone] = "OCCUPIED" /\ holder[m.zone] = m.agent
                      /\ gen[m.zone] = m.gen
                      THEN /\ phase' = [phase EXCEPT ![m.zone] = "FREE"]
                           /\ holder' = [holder EXCEPT ![m.zone] = None]
                           /\ expired' = [expired EXCEPT ![m.zone] = FALSE]
                      ELSE /\ TRUE
                           /\ UNCHANGED << phase, holder, expired >>
           /\ pc' = [pc EXCEPT !["network"] = "Deliver"]
           /\ UNCHANGED << pos, req, token, gen >>

Network == Deliver

(* Allow infinite stuttering to prevent deadlock on termination. *)
Terminating == /\ \A self \in ProcSet: pc[self] = "Done"
               /\ UNCHANGED vars

Next == Network
           \/ (\E self \in Agents: Client(self))
           \/ (\E self \in Zones: Timer(self))
           \/ Terminating

Spec == Init /\ [][Next]_vars

Termination == <>(\A self \in ProcSet: pc[self] = "Done")

\* END TRANSLATION

Occupants(z) == {a \in Agents : pos[a] = "in_zone" /\ req[a] = z}

TypeOK ==
    /\ pos \in [Agents -> {"before_line", "in_zone", "exited"}]
    /\ req \in [Agents -> Zones \cup {None}]
    /\ token \in [Agents -> {NoToken} \cup [zone : Zones, gen : 1..MaxGen]]
    /\ phase \in [Zones -> {"FREE", "RESERVED", "OCCUPIED"}]
    /\ holder \in [Zones -> Agents \cup {None}]
    /\ gen \in [Zones -> 0..MaxGen]
    /\ expired \in [Zones -> BOOLEAN]
    /\ pending \subseteq [agent : Agents, zone : Zones, gen : 1..MaxGen, copy : {1, 2}]

TableOK ==
    \A z \in Zones :
        /\ (phase[z] = "FREE") <=> (holder[z] = None)
        /\ phase[z] # "FREE" => gen[z] > 0
        /\ phase[z] = "FREE" => ~expired[z]
        /\ phase[z] = "RESERVED" =>
              /\ pos[holder[z]] = "before_line" /\ req[holder[z]] = z
              /\ token[holder[z]] = IF expired[z] THEN NoToken ELSE Token(z, gen[z])

PhysicalExclusion == \A z \in Zones : Cardinality(Occupants(z)) <= 1

OccupantAgreement ==
    \A a \in Agents : pos[a] = "in_zone" =>
        \E z \in Zones :
            /\ req[a] = z /\ phase[z] = "OCCUPIED" /\ holder[z] = a
            /\ token[a] = Token(z, gen[z])

\* OCCUPIED may also mean that the exit acknowledgement is still in flight.
ExitEvidence ==
    \A z \in Zones : phase[z] = "OCCUPIED" =>
        \/ holder[z] \in Occupants(z)
        \/ /\ pos[holder[z]] = "exited"
           /\ \E m \in pending : m.agent = holder[z] /\ m.zone = z /\ m.gen = gen[z]

\* The timers/network are listeners. Only a fully drained run may idle.
Drained ==
    /\ \A a \in Agents : pc[a] = "Done"
    /\ \A z \in Zones : phase[z] = "FREE"
    /\ pending = {}
SystemNext == Next \/ (Drained /\ UNCHANGED vars)
SafetySpec == Init /\ [][SystemNext]_vars

\* Environmental assumptions for progress only. Expiry can occur at any time.
FairSpec ==
    /\ SafetySpec
    /\ \A a \in Agents : WF_vars(Grant(a)) /\ WF_vars(Cross(a)) /\ WF_vars(Leave(a))
    /\ \A z \in Zones : WF_vars(Reclaim(z))
    /\ WF_vars(Deliver)

Service ==
    \A a \in Agents : (pc[a] = "Grant") ~>
        (\E z \in Zones : holder[z] = a /\ phase[z] = "RESERVED"
                          /\ token[a] = Token(z, gen[z]))
Clearance ==
    \A z \in Zones, g \in 1..MaxGen :
        (phase[z] = "OCCUPIED" /\ gen[z] = g) ~> (phase[z] = "FREE" \/ gen[z] # g)

=============================================================================
