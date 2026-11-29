# Proposed supervision for reported instruction persistence

This specification follows the 32-case internal development review. It defines the next label-construction stage before fitting a survival model.

## Unit and endpoint

An instruction unit identifies an incident, the publication that first states the instruction, affected route or route set, direction, station or bounded segment, and the operational action. Actions include skipping, local versus express operation, rerouting, temporary termination and altered boarding. Separate components receive separate units. A change from delays to a reroute starts an instruction episode at the reroute message.

The endpoint is the first later explicit report that ends or supersedes that same instruction over matching route, direction and spatial coverage. A new instruction at another location does not end the earlier unit. Metadata-only changes do not end it. Explicit station-call restoration can end a stopping-pattern instruction while residual delays continue.

The target is time to reported restoration or supersession, measured from instruction publication. A physical service-restoration target would require independent operational observations. Forecast-time features include only message versions already available at the origin.

## Labels and ambiguity

Record first-positive and endpoint alert IDs, supporting spans, route, direction, station/segment, action, endpoint type and reviewer confidence. Distinguish full matching restoration, partial matching restoration, superseding instruction, unconfirmed omission and unresolved history. Keep clauses pertaining to separate planned work outside the unit.

An omitted instruction cannot receive an automatic restoration label. For partial restoration, split components when the text supports that division. Otherwise mark ambiguity. A reviewed end date and the archive boundary must be kept distinct. A survival likelihood needs documented observation coverage and a defensible censoring time; the last message alone cannot establish ongoing physical disruption.

## Training and evaluation

First build an outcome-blind development annotation set with paired rule and Qwen candidate extractions and an internal reference. Report omissions, contradictions and unresolved route or spatial scope. Obtain independent annotations on a sample before treating agreement as established. Preserve every abstention.

A duration model may use later messages only as labels for earlier training incidents. Cross-fit predicted persistence before supplying it to a demand head. Compare native-state-and-age, full-text duration and semantic-unit duration models on identical incident units and censoring conventions. Evaluate calibration and proper survival scores in addition to time errors on observed endpoints. Document how partial and unresolved labels affect the evaluated population.

After labels and origins are credible, combine predicted persistence with dated network-segment features and the demand model. Existing March–May results remain development evidence. Final model selection, practical comparator and analysis must be frozen before candidate confirmation blocks are opened.
